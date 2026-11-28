"""synthetic_test_only: analytic controls, never model experiment results."""
import copy
import importlib.util
import math
import unittest

from causal_guidance.data.actions import hold_pose, translation_path, clip_and_normalize, validate_distinct_actions
from causal_guidance.data.cases import validate_case, validate_cases, validate_splits, validate_measurement_metadata
from causal_guidance.measurements.metrics import landmark_metrics
from causal_guidance.sampling.decode_layout import decode_chunks, validate_sequence_safe
from causal_guidance.sampling.scheduler_adapter import euler_clean_coefficients, predict_clean_latent

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
if TORCH_AVAILABLE:
    import torch
    from causal_guidance.measurements.losses import masked_l1, locality_terms, robust_path_error
    from causal_guidance.measurements.masks import validate_mask
    from causal_guidance.measurements.metrics import background_metrics, factual_psnr


def synthetic_case(case_id="toy", scene_id="toy_scene", split="dev"):
    return {"case_id": case_id, "scene_id": scene_id, "episode_id": "toy_episode", "dataset_version": "synthetic_test_only",
            "history_indices": [0, 1], "history_timestamps": [0., 0.1], "future_indices": [2, 3], "future_timestamps": [0.2, 0.3],
            "sampling_interval_seconds": 0.1, "camera_ids": ["static"], "view_order": ["static"], "image_size_hw": [3, 4],
            "image_transforms": [], "initial_state": [0.4, 0.0, 0.2, 0., 0., 0., 0.5], "instruction": "toy only",
            "action_pairs": [{"pair_id": "replay_hold"}], "calibration_id": None, "mask_ids": [], "split": split,
            "eligibility": "pending", "review_status": "unreviewed", "evidence_type": "synthetic_test_only"}


class TestActionSemantics(unittest.TestCase):
    def test_hold_repeats_absolute_pose_without_aliasing(self):
        pose = [.4, -.1, .3, 1.2, 0., .1, .7]
        hold = hold_pose(pose, 5)
        self.assertEqual(hold, [pose] * 5)
        hold[0][0] = 999
        self.assertEqual(hold[1][0], .4)
        self.assertEqual(pose[0], .4)

    def test_translation_slot_convention_and_fixed_orientation(self):
        pose = [1., 2., 3., .2, .3, .4, .5]
        path = translation_path(pose, [.2, 0., 0.], 3, include_current=True)
        self.assertEqual(path[0], pose)
        self.assertAlmostEqual(path[-1][0], 1.2)
        self.assertEqual(path[-1][3:], pose[3:])
        future = translation_path(pose, [.2, 0., 0.], 2)
        self.assertAlmostEqual(future[0][0], 1.1)
        with self.assertRaises(ValueError):
            translation_path(pose, [.2, 0., 0.], 1, include_current=True)

    def test_clipping_collapsed_pair_rejected(self):
        a = clip_and_normalize([[2.]], [0.], [1.], [0.], [1.])
        b = clip_and_normalize([[3.]], [0.], [1.], [0.], [1.])
        self.assertEqual(a["requested"], [[2.]])
        self.assertEqual(a["effective"], [[1.]])
        with self.assertRaises(ValueError):
            validate_distinct_actions(a["normalized"], b["normalized"], .01)
        self.assertAlmostEqual(validate_distinct_actions([[-1.]], [[1.]], .01), 2.)

    def test_bad_percentiles_and_nonfinite_pose_fail(self):
        with self.assertRaises(ValueError):
            clip_and_normalize([[1.]], [0.], [2.], [1.], [1.])
        with self.assertRaises(ValueError):
            hold_pose([float("nan")], 2)


class TestManifests(unittest.TestCase):
    def test_valid_case_and_empty_summary(self):
        self.assertIsNotNone(validate_case(synthetic_case()))
        self.assertEqual(validate_cases([]), {"cases": 0, "scenes": 0, "eligible_cases": 0})

    def test_scene_leakage_and_duplicate_case(self):
        dev = synthetic_case()
        test = synthetic_case("other", split="test")
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_splits([dev], [test])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_cases([dev, copy.deepcopy(dev)])
        test["scene_id"] = "different"
        self.assertEqual(validate_splits([dev], [test])["test"]["scenes"], 1)

    def test_current_frame_never_counted_as_future(self):
        case = synthetic_case()
        case["future_indices"][0] = 1
        with self.assertRaisesRegex(ValueError, "exclude current"):
            validate_case(case)

    def test_no_synthetic_model_case_or_fabricated_review(self):
        case = synthetic_case()
        case["eligibility"] = "eligible"
        with self.assertRaisesRegex(ValueError, "synthetic"):
            validate_case(case)
        case = synthetic_case()
        case["review_status"] = "human_reviewed"
        with self.assertRaisesRegex(ValueError, "review_evidence"):
            validate_case(case)

    def test_mask_and_calibration_camera_resolution(self):
        case = synthetic_case()
        case["mask_ids"] = ["m"]
        masks = {"m": {"camera_id": "static", "image_size_hw": [3, 4], "source": "observed_initial"}}
        self.assertTrue(validate_measurement_metadata(case, masks, {}))
        masks["m"]["source"] = "generated_output"
        with self.assertRaises(ValueError):
            validate_measurement_metadata(case, masks, {})
        masks["m"]["source"] = "observed_initial"
        case["calibration_id"] = "c"
        calibration = {"c": {"camera_id": "wrist", "image_size_hw": [3, 4]}}
        with self.assertRaises(ValueError):
            validate_measurement_metadata(case, masks, calibration)


class TestLayoutAndSchedulerAlgebra(unittest.TestCase):
    def test_legacy_cross_camera_diagnostic(self):
        chunks = decode_chunks(1, 1, 3, 5, 7, "legacy_upstream")
        self.assertEqual([len(x) for x in chunks], [7, 7, 1])
        self.assertEqual([len({x.view for x in chunk}) for chunk in chunks], [2, 2, 1])
        with self.assertRaises(ValueError):
            validate_sequence_safe(chunks)

    def test_sequence_safe_covers_every_frame_once(self):
        chunks = decode_chunks(2, 2, 3, 5, 2)
        self.assertTrue(validate_sequence_safe(chunks))
        labels = [f for c in chunks for f in c]
        self.assertEqual(len(labels), 2 * 2 * 3 * 5)
        self.assertEqual(len(set(labels)), len(labels))
        self.assertLessEqual(max(map(len, chunks)), 2)

    def test_euler_coefficients_and_explicit_support_boundary(self):
        self.assertEqual(euler_clean_coefficients(0.), (1., 0.))
        a, b = euler_clean_coefficients(3.)
        self.assertAlmostEqual(a, .1)
        self.assertAlmostEqual(b, -3 / math.sqrt(10))
        self.assertEqual(euler_clean_coefficients(3., "epsilon"), (1., -3.))
        for args in [(1., "sample", 0.), (1., "v_prediction", 1.), (-1., "epsilon", 0.)]:
            with self.assertRaises(ValueError):
                euler_clean_coefficients(*args)


class TestMetricFailureControls(unittest.TestCase):
    def test_repeated_landmark_does_not_follow_nonzero_action(self):
        score = landmark_metrics([[1., 1.], [1., 1.]], [[2., 1.], [4., 1.]], [1., 1.], [3, 4], .5)
        self.assertAlmostEqual(score["endpoint_error_normalized"], .6)
        self.assertFalse(score["direction_correct"])
        self.assertIsNone(score["direction_cosine"])
        self.assertEqual(score["motion_magnitude_ratio"], 0.)

    def test_missing_endpoint_is_null_not_zero(self):
        score = landmark_metrics([[1., 1.], None], [[2., 1.], [4., 1.]], [1., 1.], [3, 4], .5, [True, False])
        self.assertIsNone(score["endpoint_error_normalized"])
        self.assertEqual(score["reason"], "endpoint_not_visible")
        self.assertEqual(score["valid_frames"], 1)

    def test_hold_reports_drift_without_direction(self):
        score = landmark_metrics([[2., 1.]], [[1., 1.]], [1., 1.], [3, 4], .5)
        self.assertAlmostEqual(score["hold_drift_normalized"], .2)
        self.assertIsNone(score["direction_correct"])


@unittest.skipUnless(TORCH_AVAILABLE, "torch unavailable: tensor and autograd tests not run")
class TestTensorObjectives(unittest.TestCase):
    def setUp(self):
        self.mask = torch.tensor([[1., 0.], [0., 1.]])
        self.initial = torch.zeros(3, 2, 2)

    def test_masked_units_ignore_excluded_pixels_and_normalize_time_channels(self):
        video = torch.ones(2, 3, 2, 2) * .25
        video[:, :, 0, 1] = 99.
        self.assertAlmostEqual(float(masked_l1(video, self.initial, self.mask)), .25)
        self.assertAlmostEqual(float(masked_l1(video.repeat(3, 1, 1, 1), self.initial, self.mask)), .25)

    def test_symmetric_locality_branch_average_and_zero_pair(self):
        a = torch.ones(2, 3, 2, 2) * .2
        b = torch.ones_like(a) * .8
        terms = locality_terms(a, b, self.initial, self.mask, pair_weight=0.)
        self.assertAlmostEqual(float(terms["anchor"]), .5, places=6)
        self.assertAlmostEqual(float(terms["pair"]), .6, places=6)
        self.assertAlmostEqual(float(terms["total"]), .5, places=6)
        swapped = locality_terms(b, a, self.initial, self.mask, pair_weight=0.)
        self.assertTrue(torch.equal(terms["total"], swapped["total"]))

    def test_invalid_masks_are_errors(self):
        for mask in [torch.zeros(2, 2), torch.ones(2, 2) * .5, torch.tensor([[float("nan")]])]:
            with self.assertRaises(ValueError):
                validate_mask(mask)
        with self.assertRaises(ValueError):
            validate_mask(torch.ones(2, 2, requires_grad=True))

    def test_static_video_perfect_background_but_bad_action(self):
        video = self.initial.unsqueeze(0).repeat(2, 1, 1, 1)
        result = background_metrics(video, video, self.initial, self.mask)
        self.assertEqual(result["background_drift_mean"], 0.)
        self.assertEqual(result["pair_background_difference"], 0.)
        action = landmark_metrics([[0., 0.]], [[3., 4.]], [0., 0.], [3, 4], .1)
        self.assertEqual(action["endpoint_error_normalized"], 1.)
        self.assertFalse(action["direction_correct"])

    def test_huber_known_normalized_offset_and_no_visibility(self):
        p = torch.tensor([[0., 0.]])
        q = torch.tensor([[3., 4.]])
        self.assertAlmostEqual(float(robust_path_error(p, q, [3, 4], delta=.1)), .095, places=6)
        with self.assertRaises(ValueError):
            robust_path_error(p, q, [3, 4], visible=torch.tensor([False]))

    def test_huber_directional_derivative_and_small_descent(self):
        p = torch.tensor([[.3, .4], [.1, .2]], requires_grad=True)
        q = torch.zeros_like(p)
        direction = torch.tensor([[.2, -.1], [.1, .1]])
        def objective(x):
            return robust_path_error(x, q, [3, 4], delta=1.)
        loss = objective(p)
        grad, = torch.autograd.grad(loss, p)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.)
        epsilon = .001
        numerical = (objective(p.detach() + epsilon * direction) - objective(p.detach() - epsilon * direction)) / (2 * epsilon)
        analytic = (grad * direction).sum()
        self.assertAlmostEqual(float(numerical), float(analytic), delta=1e-6)
        self.assertLess(float(objective(p.detach() - .1 * grad)), float(loss))

    def test_clean_estimate_preserves_model_output_input_derivative(self):
        sample = torch.tensor([1., 2.], requires_grad=True)
        output = sample.square()
        clean = predict_clean_latent(sample, output, 1.)
        grad, = torch.autograd.grad(clean.sum(), sample)
        expected = .5 - math.sqrt(2) * sample.detach()
        self.assertTrue(torch.allclose(grad, expected, atol=1e-6))

    def test_zero_mse_psnr_serializable(self):
        video = torch.zeros(2, 3, 2, 2)
        score = factual_psnr(video, video)
        self.assertIsNone(score["psnr_db"])
        self.assertEqual(score["reason"], "exact_match")
        self.assertAlmostEqual(factual_psnr(video, video + .1)["psnr_db"], 20., places=5)


@unittest.skipUnless(TORCH_AVAILABLE and importlib.util.find_spec("diffusers") is not None,
                     "torch/diffusers unavailable: actual scheduler comparison not run")
class TestInstalledEulerScheduler(unittest.TestCase):
    def test_clean_estimate_matches_disposable_scheduler_at_every_step(self):
        from diffusers import EulerDiscreteScheduler
        for prediction_type in ("v_prediction", "epsilon"):
            scheduler = EulerDiscreteScheduler(prediction_type=prediction_type)
            scheduler.set_timesteps(5)
            sample = torch.tensor([[.1, .2], [.3, .4]])
            for index, timestep in enumerate(scheduler.timesteps):
                output = sample * .3
                before = scheduler.step_index
                clean = predict_clean_latent(sample, output, float(scheduler.sigmas[index]), prediction_type)
                self.assertEqual(scheduler.step_index, before)
                scheduler.scale_model_input(sample, timestep)
                actual = scheduler.step(output, timestep, sample, s_churn=0.)
                self.assertTrue(torch.allclose(clean, actual.pred_original_sample, atol=1e-6, rtol=1e-6))
                self.assertEqual(scheduler.step_index, index + 1)
                sample = actual.prev_sample


if __name__ == "__main__":
    unittest.main()
