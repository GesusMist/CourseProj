"""CPU-only arithmetic on immutable saved diagnostic tensors; no new derivatives."""
import hashlib
import json
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path('/home/shig/CS689Zhengzhong')
RECORD = ROOT / 'docs/environment/continuation_20261128/strict_retry/run.json'
OUT = Path('/tmp/cs689_saved_precision_20261128.json')
record = json.loads(RECORD.read_text())
run = ROOT / 'results/milestone2' / record['run_id']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert sha(RECORD) == sha(run / 'run.json')
assert record['status'] == 'completed' and record['frozen_state_unchanged'] and record['sources_unchanged']
verified = {}

def load(entry):
    path = run / entry['path']
    assert sha(path) == entry['sha256'], str(path)
    values = torch.load(path, map_location='cpu', weights_only=True)
    assert set(values) == set(entry['tensors'])
    for key, value in values.items():
        spec = entry['tensors'][key]
        native = value.contiguous()
        digest = hashlib.sha256(str(native.shape).encode() + str(native.dtype).encode()
                                + native.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        assert digest == spec['sha256'] and list(value.shape) == spec['shape']
        assert str(value.dtype) == spec['dtype'] and torch.isfinite(value).all()
    verified[entry['path']] = entry['sha256']
    return values

def norm(x):
    return float(x.double().norm())

def compare(reference, value):
    a, b = reference.double(), value.double()
    delta = b - a
    na, nb = norm(a), norm(b)
    return {'reference_l2': na, 'value_l2': nb, 'difference_l2': norm(delta),
            'relative_l2': norm(delta) / na if na else None,
            'max_abs': float(delta.abs().max()),
            'fraction_different': float((a != b).double().mean()),
            'value_equal': bool(torch.equal(a, b)),
            'cosine': float((a * b).sum()) / (na * nb) if na and nb else None}

result = {'source_run': record['run_id'], 'run_json_sha256': sha(RECORD),
          'device': 'cpu', 'threads': 1, 'new_derivative_evaluations': 0,
          'inference_updates_applied': 0, 'reference_convention': 'separately summed anchor + pair, FP64 unless specified',
          'limitations': ['Saved BF16 components already contain upstream rounding; reconstructing their sum cannot recover an exact gradient.',
                         'Combined and separate denoiser calls receive different saved clean-gradient vectors; model residual does not isolate denoiser rounding.',
                         'Vector components interact and cancel; their norms are not additive causal shares.',
                         'No loss after an applied update or final-video outcome is evaluated.'],
          'branches': {}}

for branch in ('0', '1'):
    info = record['branches'][branch]
    combined = load(info['denoiser_repeats'][0])
    combined['clean_gradient'] = load(info['decoder_repeats'][0])['clean_gradient']
    objs = {'combined': combined, **{name: load(info['objective_gradients'][name])
                                   for name in ('anchor', 'pair', 'zero_pair')}}
    cots = {name: load(info['cotangents'][name]) for name in objs}
    out = {'combined_vs_separate_sum': {}, 'same_component_accumulation': {}, 'cotangent_identity': {}}
    for key in ('clean_gradient', 'direct_gradient', 'model_gradient', 'latent_gradient'):
        reference = objs['anchor'][key].double() + objs['pair'][key].double()
        out['combined_vs_separate_sum'][key] = compare(reference, objs['combined'][key])
    for view in cots['combined']:
        out['cotangent_identity'][view] = {
            'fp64_separate_sum_vs_combined': compare(cots['anchor'][view].double() + cots['pair'][view].double(), cots['combined'][view]),
            'native_fp32_separate_sum_vs_combined': compare(cots['anchor'][view] + cots['pair'][view], cots['combined'][view])}
    high_sums, rounding = {}, {}
    for name, values in objs.items():
        d, m, g = [values[k] for k in ('direct_gradient', 'model_gradient', 'latent_gradient')]
        assert d.dtype == m.dtype == torch.bfloat16 and g.dtype == torch.float32
        high = d.double() + m.double()
        fp32 = d.float() + m.float()
        bf16 = (d + m).float()
        assert torch.equal(bf16, g)
        high_sums[name] = high
        rounding[name] = g.double() - high
        out['same_component_accumulation'][name] = {
            'fp64_sum_vs_saved_bf16_sum': compare(high, g),
            'fp64_sum_vs_fp32_sum': compare(high, fp32),
            'direct_model_cancellation_ratio': norm(high) / (norm(d) + norm(m)),
            'saved_bf16_sum_reconstructs_exactly': True}
    high_reference = high_sums['anchor'] + high_sums['pair']
    out['fp64_accumulated_combined_vs_separate_sum'] = compare(high_reference, high_sums['combined'])
    gref = objs['anchor']['latent_gradient'].double() + objs['pair']['latent_gradient'].double()
    defect = objs['combined']['latent_gradient'].double() - gref
    components = {
        'direct_component_defect': objs['combined']['direct_gradient'].double() - objs['anchor']['direct_gradient'].double() - objs['pair']['direct_gradient'].double(),
        'model_component_defect': objs['combined']['model_gradient'].double() - objs['anchor']['model_gradient'].double() - objs['pair']['model_gradient'].double(),
        'final_addition_rounding_defect': rounding['combined'] - rounding['anchor'] - rounding['pair']}
    identity_error = defect - sum(components.values())
    assert torch.count_nonzero(identity_error) == 0
    out['exact_residual_decomposition'] = {
        'identity_max_abs_error': float(identity_error.abs().max()),
        'components': {name: {'l2': norm(value), 'relative_to_separate_latent_sum': norm(value) / norm(gref),
                              'projection_on_total_residual_over_residual_squared': float((value * defect).sum()) / norm(defect)**2}
                       for name, value in components.items()},
        'final_rounding_defect_norm_over_total_residual_norm': norm(components['final_addition_rounding_defect']) / norm(defect)}
    result['branches'][branch] = out

result['verified_files'] = verified
result['script_sha256'] = sha(Path(__file__))
OUT.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'output': str(OUT), 'script_sha256': result['script_sha256'], 'verified_files': len(verified),
    'branches': {b: {'stage_relative_residuals': {k: v['relative_l2'] for k,v in r['combined_vs_separate_sum'].items()},
                     'fp64_accumulation_residual': r['fp64_accumulated_combined_vs_separate_sum']['relative_l2'],
                     'final_rounding_defect_relative_to_total': r['exact_residual_decomposition']['final_rounding_defect_norm_over_total_residual_norm'],
                     'per_objective_final_addition_rounding_relative': {k:v['fp64_sum_vs_saved_bf16_sum']['relative_l2'] for k,v in r['same_component_accumulation'].items()},
                     'max_fp32_vs_fp64_accumulation_relative': max(v['fp64_sum_vs_fp32_sum']['relative_l2'] for v in r['same_component_accumulation'].values()),
                     'cotangent_relative_residuals': {k:v['fp64_separate_sum_vs_combined']['relative_l2'] for k,v in r['cotangent_identity'].items()}}
                 for b,r in result['branches'].items()}}, indent=2))
