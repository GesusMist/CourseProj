"""Clone-only comparisons of saved exact and native detached-denoiser gradients."""
from __future__ import annotations


def loss_changes(before_losses, after_losses):
    import math
    if set(before_losses) != set(after_losses):
        raise ValueError('Response loss keys changed')
    losses = {key: {'before': float(before_losses[key]), 'after': float(after_losses[key]),
                   'actual_change': float(after_losses[key]) - float(before_losses[key])}
              for key in before_losses}
    if not all(math.isfinite(v) for row in losses.values() for v in row.values()):
        raise FloatingPointError('Response losses are nonfinite')
    return losses


def projected_changes(delta, anchor_gradient, pair_gradient, combined_gradient, used_gradient):
    """FP64 bookkeeping; approximation projections are not true derivative claims."""
    predicted = {'anchor': float((anchor_gradient.double() * delta.double()).sum()),
                 'pair': float((pair_gradient.double() * delta.double()).sum())}
    predicted['total_from_separate_gradients'] = predicted['anchor'] + predicted['pair']
    predicted['total_from_combined_gradient'] = float((combined_gradient.double() * delta.double()).sum())
    predicted['used_gradient_objective'] = float((used_gradient.double() * delta.double()).sum())
    return predicted


def clone_response(sample, gradient, evaluate_updated, before_losses,
                   anchor_gradient, pair_gradient, combined_gradient,
                   step_size, trust_ratio):
    """Existing bounded update at a prescribed strength; never update a solver."""
    import torch
    from causal_guidance.sampling.guided import bounded_correction
    original = sample.detach().clone()
    updated, correction = bounded_correction(original.clone(), gradient, step_size, trust_ratio)
    after_losses, tensors = evaluate_updated(updated)
    losses = loss_changes(before_losses, after_losses)
    delta = updated.float() - original.float()
    predicted = projected_changes(delta, anchor_gradient, pair_gradient, combined_gradient, gradient)
    if not torch.equal(sample, original):
        raise RuntimeError('Response diagnostic mutated original latent')
    return {'correction': correction, 'losses': losses, 'first_order_predicted_changes': predicted,
            'original_latent_unchanged': True, 'sampler_update_applied': False,
            'other_branch_policy': 'original decoded snapshot held fixed',
            'note': 'Local response on a clone; no solver advance or final-video efficacy measurement'}, {
                'updated_latent': updated, 'realized_delta_fp32': delta, **tensors}


def require_reference_response(response, reference, tensor_comparisons):
    """Strict bridge of every prior scientific response field and native tensor."""
    expected = {key: value for key, value in reference.items() if key != 'artifact'}
    if response != expected:
        raise RuntimeError('Exact-mode response record differs from pinned precision reference')
    if not tensor_comparisons or not all(x['exact_equal'] for x in tensor_comparisons.values()):
        raise RuntimeError('Exact-mode response tensors differ from pinned precision reference')
    return {'scientific_record_exact': True, 'native_tensors_exact': True,
            'record_fields_compared': sorted(expected), 'tensor_comparisons': tensor_comparisons,
            'ignored_record_fields': ['artifact: independently checked by native tensor comparison'],
            'numeric_tolerance': 0.0}
