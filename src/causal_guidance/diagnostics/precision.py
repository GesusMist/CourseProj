"""FP64 bookkeeping of native fixed-state VJPs, without changing model precision."""
from __future__ import annotations

from pathlib import Path
import hashlib

from causal_guidance.diagnostics.guidance import tensor_comparison, tensor_fingerprint


def load_artifact(directory, entry):
    """Validate file and native tensor hashes before loading a saved reference."""
    import torch
    directory = Path(directory).resolve()
    path = (directory / entry['path']).resolve()
    if path.parent != directory or path.suffix != '.pt':
        raise ValueError('Reference tensor must be a direct .pt artifact')
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError('Reference artifact file hash changed')
    values = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(values, dict) or set(values) != set(entry['tensors']):
        raise ValueError('Reference tensor keys changed')
    for key, value in values.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError('Reference artifact contains a non-tensor')
        actual = tensor_fingerprint(value)
        if any(actual[field] != entry['tensors'][key][field] for field in ('shape', 'dtype', 'elements', 'sha256')):
            raise ValueError('Reference tensor fingerprint changed: ' + key)
    return values


def fp32_sum(first, second):
    """Explicit native FP32 sum; never silently upgrade the derivative inputs."""
    import torch
    if first.dtype != torch.float32 or second.dtype != torch.float32 or first.shape != second.shape:
        raise ValueError('Controlled sum requires matching FP32 tensors')
    return first + second


def residual_decomposition(combined, explicit_sum, anchor, pair):
    """Partition native response defect with common FP64 reporting denominator.

    The input term includes changes in the incoming clean gradient. The response
    term measures numerical additivity, including representation of the explicit
    FP32 input sum. Neither identifies a particular rounding operation or kernel.
    Component norms are not additive causal percentages.
    """
    import torch
    tensors = (combined, explicit_sum, anchor, pair)
    if any(value.shape != anchor.shape for value in tensors):
        raise ValueError('Residual decomposition shapes differ')
    values = [value.detach().cpu().double() for value in tensors]
    if not all(bool(torch.isfinite(value).all()) for value in values):
        raise FloatingPointError('Residual decomposition requires finite inputs')
    c, s, a, p = values
    reference = a + p
    total, upstream, response = c - reference, c - s, s - reference
    closure = total - (upstream + response)
    denominator, total_norm = float(reference.norm()), float(total.norm())
    components = {'total': total, 'upstream_input': upstream, 'response_additivity': response}
    def metrics(value):
        norm = float(value.norm())
        return {'l2': norm, 'rms': float(value.square().mean().sqrt()),
                'relative_to_separate_fp64_sum': norm / denominator if denominator else None,
                'projection_on_total_over_total_squared': float((value * total).sum()) / total_norm**2 if total_norm else None}
    upstream_norm, response_norm = float(upstream.norm()), float(response.norm())
    native_sum = anchor.detach().cpu() + pair.detach().cpu()
    result = {'reporting_dtype': 'torch.float64', 'denominator': 'L2(F(anchor).double()+F(pair).double())',
        'reference_l2': denominator, 'components': {key: metrics(value) for key, value in components.items()},
        'closure_max_abs': float(closure.abs().max()), 'closure_l2': float(closure.norm()),
        'upstream_response_dot': float((upstream * response).sum()),
        'upstream_response_cosine': float((upstream * response).sum()) / (upstream_norm * response_norm) if upstream_norm and response_norm else None,
        'total_over_sum_component_norms': total_norm / (upstream_norm + response_norm) if upstream_norm + response_norm else None,
        'native_output_sum_vs_fp64_sum': tensor_comparison(reference, native_sum),
        'native_output_sum_dtype': str(native_sum.dtype),
        'note': 'Numerical partition, not causal shares or an exact-gradient error bound'}
    return result, {'separate_sum_fp64': reference, 'total_residual_fp64': total,
        'upstream_input_residual_fp64': upstream, 'response_additivity_residual_fp64': response,
        'closure_residual_fp64': closure}


def accumulation_comparison(terms):
    """Compare final additions of the same already-rounded native components."""
    import torch
    direct, model, total = (terms[key].detach().cpu() for key in ('direct_gradient', 'model_gradient', 'latent_gradient'))
    reference = direct.double() + model.double()
    denominator = float(direct.double().norm() + model.double().norm())
    native = (direct + model).float()
    if not torch.equal(native, total) or total.dtype != torch.float32:
        raise ValueError('Native contribution sum does not reconstruct saved gradient')
    return {'native_sum_reconstructs_total': True,
        'fp64_sum_vs_native': tensor_comparison(reference, total),
        'fp64_sum_vs_fp32_addition': tensor_comparison(reference, direct.float() + model.float()),
        'cancellation_ratio': float(reference.norm()) / denominator if denominator else None,
        'note': 'Higher precision final addition cannot recover rounding inside the native derivatives'}


def one_step_response(sample, gradient, evaluate_updated, before_losses, anchor_gradient, pair_gradient, combined_gradient):
    """Evaluate one bounded correction on a clone, with no scheduler advancement."""
    import torch
    from causal_guidance.sampling.guided import bounded_correction
    original = sample.detach().clone()
    updated, correction = bounded_correction(original.clone(), gradient, .001, .001)
    after_losses, tensors = evaluate_updated(updated)
    if set(before_losses) != set(after_losses):
        raise ValueError('Response loss keys changed')
    losses = {key: {'before': float(before_losses[key]), 'after': float(after_losses[key]),
                   'actual_change': float(after_losses[key]) - float(before_losses[key])} for key in before_losses}
    if not all(torch.isfinite(torch.tensor([item['before'], item['after']], dtype=torch.float64)).all() for item in losses.values()):
        raise FloatingPointError('Response losses are nonfinite')
    delta = updated.float() - original.float()
    predicted = {'anchor': float((anchor_gradient.double() * delta.double()).sum()),
                 'pair': float((pair_gradient.double() * delta.double()).sum())}
    predicted['total_from_separate_gradients'] = predicted['anchor'] + predicted['pair']
    predicted['total_from_combined_gradient'] = float((combined_gradient.double() * delta.double()).sum())
    predicted['used_gradient_objective'] = float((gradient.double() * delta.double()).sum())
    if not torch.equal(sample, original):
        raise RuntimeError('Response diagnostic mutated original latent')
    return {'correction': correction, 'losses': losses, 'first_order_predicted_changes': predicted,
            'original_latent_unchanged': True, 'sampler_update_applied': False,
            'other_branch_policy': 'original decoded snapshot held fixed',
            'note': 'Local response on a clone; no solver advance or final-video efficacy measurement'}, {
                'updated_latent': updated, 'realized_delta_fp32': delta, **tensors}
