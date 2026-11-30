#!/usr/bin/env python3
"""Forward-only comparison of existing guidance modes at one pinned native state."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import random
import signal
import socket
import sys
import tarfile
import time
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from causal_guidance.utils.provenance import atomic_json, digest_json, source_digest
from diagnose_guidance import sha, utc, verify_launch_snapshot, configure_launch_environment, SoftBudgetExceeded
from diagnose_precision import (plan as precision_plan, require_exact,
    REFERENCE_RUN as STRICT_RUN, REFERENCE_RUN_SHA256 as STRICT_SHA256)

POLICY = 'gradient_modes_20261129'
PRECISION_RUN = 'precision_diagnostic_20261128_761e6b2ea535fa0ea477'
PRECISION_SHA256 = '6d897f32b2a5df9c17ea6289bd608f054c417fae69975de84df60a21345dd2c5'
MODES = ('exact_current_step', 'stop_gradient_denoiser')
OBJECTIVES = ('anchor', 'combined')
STEP_SIZES = (.001, .00025)
PROTOCOL = 'docs/environment/gradient_modes_20261129/protocol.json'


def validate_config(config):
    expected = {'active_phase': 2, 'split': 'dev', 'budget_policy': POLICY,
        'case_id': 'official_899_start8', 'seed': 0, 'step': 30,
        'reference_strict_run': STRICT_RUN, 'reference_strict_run_sha256': STRICT_SHA256,
        'reference_precision_run': PRECISION_RUN, 'reference_precision_run_sha256': PRECISION_SHA256,
        'numerical_mode': 'strict_deterministic', 'cublas_workspace_config': ':4096:8',
        'network_precision': 'native_bfloat16', 'gradient_modes': list(MODES),
        'objectives': list(OBJECTIVES), 'step_sizes': list(STEP_SIZES), 'trust_ratio': .001,
        'cleanup_reserve_seconds': 90, 'phase2_gpu_hours_cap': 14.,
        'host_memory': '24G', 'gpu_type': 'a100', 'output_prefix': POLICY,
        'submission_preflight_path': 'docs/environment/gradient_modes_20261129/submission_preflight.json',
        'protocol_path': PROTOCOL, 'new_backward_calls': 0}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError('Gradient-mode setting differs from its bounded policy: ' + key)
    if not 0 < config.get('soft_budget_seconds', 0) <= 1500 or not 0 < config.get('gpu_walltime_hours', 0) <= .5:
        raise ValueError('Gradient-mode diagnostic exceeds its bounded allocation')
    if config['soft_budget_seconds'] + 120 > config['gpu_walltime_hours'] * 3600:
        raise ValueError('Gradient-mode diagnostic needs cleanup margin')


def plan(config):
    validate_config(config)
    directory = ROOT / 'results/milestone2' / PRECISION_RUN
    path = directory / 'run.json'
    if sha(path) != PRECISION_SHA256:
        raise ValueError('Pinned precision reference run changed')
    reference = json.loads(path.read_text())
    if (reference.get('run_id') != PRECISION_RUN or reference.get('status') != 'completed'
            or not reference.get('frozen_state_unchanged') or not reference.get('sources_unchanged')
            or reference.get('measurement_counts') != {'decoder_vjps': 10, 'denoiser_vjps': 10, 'clone_responses': 4}):
        raise ValueError('Gradient-mode study requires completed audited precision evidence')
    for key in ('active_phase', 'split', 'case_id', 'seed', 'step', 'numerical_mode', 'cublas_workspace_config',
                'reference_strict_run', 'reference_strict_run_sha256', 'network_precision'):
        if reference['config'][key] != config[key]:
            raise ValueError('Gradient-mode study changes reference setting: ' + key)
    specification = precision_plan(reference['config'])
    if 'fixed_state_source' not in specification:
        raise ValueError('Gradient-mode study requires pinned fixed state without prefix replay')
    entries = [reference['state_snapshot']]
    for branch in ('0', '1'):
        info = reference['branches'][branch]
        if info.get('status') != 'completed' or not info.get('current_latent_unchanged') or info.get('scheduler_step_index') != 30:
            raise ValueError('Reference branch lacks fixed-state completion')
        entries += [info['denoiser'][name]['artifact'] for name in ('anchor', 'pair', 'combined')]
        entries += [info['responses'][name]['artifact'] for name in OBJECTIVES]
    manifests = {}
    for entry in entries:
        artifact = (directory / entry['path']).resolve()
        if artifact.parent != directory.resolve() or artifact.suffix != '.pt' or sha(artifact) != entry['sha256']:
            raise ValueError('Precision reference artifact changed')
        manifests[entry['path']] = entry['sha256']
    protocol_path = ROOT / PROTOCOL
    if sha(protocol_path) != config.get('protocol_sha256'):
        raise ValueError('Frozen diagnostic protocol changed')
    return {**specification, 'budget_policy': POLICY, 'soft_budget_seconds': config['soft_budget_seconds'],
        'reference_precision': str(directory.resolve()), 'reference_precision_run_sha256': PRECISION_SHA256,
        'reference_precision_artifact_sha256': manifests, 'protocol_sha256': sha(protocol_path),
        'decoder_vjp_measurements_planned': 0, 'denoiser_vjp_measurements_planned': 0,
        'model_forwards_planned': 18, 'selected_view_decodes_planned': 18,
        'clone_response_measurements_planned': 16, 'paired_derived_rows_planned': 8,
        'gradient_modes': list(MODES), 'objectives': list(OBJECTIVES), 'step_sizes': list(STEP_SIZES),
        'trust_ratio': .001, 'inference_updates_applied': 0, 'solver_advances': 0,
        'derivative_policy': 'reuse pinned strict native gradients only after fresh exact forward identity gates'}


def probe_identifier(branch, objective, mode, step):
    return f'b{branch}_{objective}_{mode}_s' + format(step, '.5f').replace('.', 'p')


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    import yaml
    config_path = Path(args.config)
    if not config_path.is_absolute(): config_path = ROOT / config_path
    config = yaml.safe_load(config_path.read_text())
    specification = plan(config)
    if args.plan:
        print(json.dumps(specification, indent=2)); return
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Model diagnostics require a Slurm GPU allocation')
    verify_launch_snapshot(config_path)
    configure_launch_environment(config)
    paths = sorted((ROOT / 'src').rglob('*.py')) + sorted((ROOT / 'scripts').rglob('*.py')) + [config_path,
        ROOT / 'scripts/env_paths.sh', ROOT / 'scripts/activate_env.sh', ROOT / 'slurm/gradient_modes.sbatch', ROOT / PROTOCOL]
    sources = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    identifier = digest_json({'config': config, 'sources': sources, 'inputs': specification['inputs_sha256']})[:20]
    output = Path(os.environ['PROJECT_STORAGE']) / 'results/milestone2' / (POLICY + '_' + identifier)
    output.mkdir(parents=True, exist_ok=False)
    counts = {'new_decoder_vjps': 0, 'new_denoiser_vjps': 0, 'model_forwards': 0,
              'selected_view_decodes': 0, 'clone_responses': 0, 'paired_derived_rows': 0}
    record = {'status': 'running', 'run_id': output.name, 'started_utc': utc(),
        'slurm_job_id': os.environ['SLURM_JOB_ID'], 'host': socket.gethostname(),
        'config': config, 'specification': specification, 'source_manifest': sources,
        'evidence_type': 'forward_only_fixed_state_gradient_mode_response', 'holdout_consumed': False,
        'launch_source_digest': os.environ['DIAGNOSTIC_EXPECTED_SOURCE_DIGEST'],
        'launch_config_sha256': os.environ['DIAGNOSTIC_EXPECTED_CONFIG_SHA256'],
        'warmup_policy': 'Saved identical pre-step30 latents; no prefix replay',
        'inference_updates_applied': 0, 'solver_advances': 0, 'observation_encodings': 0, 'noise_draws': 0,
        'completed_stages': [], 'branches': {}, 'probes': [], 'paired_responses': [],
        'startup_timing': {}, 'measurement_counts': counts,
        'probe_scope': 'native BF16 fixed-state clones; saved derivatives; no solver or rollout advancement'}
    atomic_json(output / 'run.json', record)
    atomic_json(output / 'source_manifest.json', sources)
    atomic_json(output / 'input_manifest.json', specification)
    try:
        with tarfile.open(output / 'source_snapshot.tar.gz', 'w:gz') as archive:
            for path in paths: archive.add(path, arcname=str(path.relative_to(ROOT)))
        import numpy as np
        allowed = ('initial', 'condition_latents', 'history_latents', 'raw_noise', 'mask',
            'replay_requested_poses', 'hold_requested_poses', 'replay_effective_poses', 'hold_effective_poses')
        with np.load(Path(specification['inputs']) / 'inputs.npz', allow_pickle=False) as saved:
            arrays = {key: saved[key].copy() for key in allowed}
        np.savez_compressed(output / 'observed_inputs.npz', **arrays)
        record['observed_inputs_sha256'] = sha(output / 'observed_inputs.npz')
    except BaseException as exc:
        record.update(status='failed', reason=repr(exc), traceback=traceback.format_exc(), finished_utc=utc())
        atomic_json(output / 'run.json', record); raise

    def checkpoint(stage=None):
        if stage: record['completed_stages'].append(stage)
        record['elapsed_seconds'] = time.monotonic() - started
        atomic_json(output / 'run.json', record)
        atomic_json(output / 'summary.json', record)
        if stage: print(json.dumps({'stage': stage, 'elapsed_seconds': record['elapsed_seconds']}), flush=True)

    def startup_event(name):
        record['startup_timing'][name] = {'elapsed_seconds': time.monotonic() - started, 'utc': utc()}
        record['current_stage'] = name; checkpoint()
        print(json.dumps({'startup_stage': name, **record['startup_timing'][name]}), flush=True)

    def budget():
        if time.monotonic() - started > config['soft_budget_seconds'] - config['cleanup_reserve_seconds']:
            raise SoftBudgetExceeded('Soft deadline reached; completed probes preserved')

    def interrupted(signum, frame):
        record.update(received_signal=signum, signal_received_utc=utc(),
                      signal_received_elapsed_seconds=time.monotonic() - started)
        atomic_json(output / 'signal.json', {k: record.get(k) for k in (
            'received_signal', 'signal_received_utc', 'signal_received_elapsed_seconds', 'current_stage')})
        raise InterruptedError('Signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    agent = None; before = None
    try:
        startup_event('runtime_import_started')
        import torch
        from causal_guidance.backbone.ctrl_world_adapter import load_native_agent, frozen_state_digest
        from causal_guidance.sampling.guided import (_prepare_branch, _model_output, _selected_video,
            _loss_terms, staged_latent_gradient)
        from causal_guidance.sampling.paired import NEUTRAL_INSTRUCTION
        from causal_guidance.sampling.scheduler_adapter import predict_clean_latent, euler_clean_coefficients
        from causal_guidance.diagnostics.guidance import (tensor_fingerprint, tensor_comparison,
            load_fixed_state, initialize_fixed_scheduler, gradient_geometry)
        from causal_guidance.diagnostics.precision import load_artifact
        from causal_guidance.diagnostics.gradient_modes import (clone_response, loss_changes,
            projected_changes, require_reference_response)
        reference_dir = Path(specification['reference_precision'])
        reference = json.loads((reference_dir / 'run.json').read_text())
        startup_event('import_ready')
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        if not torch.cuda.is_available(): raise RuntimeError('No allocated CUDA device')
        torch.backends.cudnn.benchmark = False
        random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        record['numerical_backend'] = {'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(), 'cudnn': torch.backends.cudnn.version(),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}
        if record['numerical_backend'] != reference['numerical_backend']:
            raise RuntimeError('Numerical backend differs from pinned precision reference')
        assets = Path(os.environ['PROJECT_STORAGE']) / 'assets'
        budget(); startup_event('model_load_started')
        agent, _ = load_native_agent({'upstream_path': str(ROOT / 'third_party/Ctrl-World'),
            'svd_model_path': str(assets / 'stabilityai--stable-video-diffusion-img2vid'),
            'clip_model_path': str(assets / 'openai--clip-vit-base-patch32'),
            'checkpoint_path': str(assets / 'yjguo--Ctrl-World/checkpoint-10000.pt'), 'steps': 50})
        startup_event('model_constructed')
        record['model_loading_seconds'] = record['startup_timing']['model_constructed']['elapsed_seconds'] - record['startup_timing']['model_load_started']['elapsed_seconds']
        startup_event('prehash_started'); before = frozen_state_digest(agent.model); startup_event('prehash_finished')
        record['frozen_state_before_sha256'] = before
        if before != reference['frozen_state_before_sha256']:
            raise RuntimeError('Model differs from pinned precision reference')
        checkpoint('model_loaded_frozen_verified'); budget()
        def model_tensor(key): return torch.from_numpy(arrays[key]).to(agent.device, agent.dtype)
        condition, history, noise = [model_tensor(k) for k in ('condition_latents', 'history_latents', 'raw_noise')]
        for branch in ('replay', 'hold'):
            actual = agent.normalize_bound(arrays[branch + '_requested_poses'], agent.state_p01, agent.state_p99)
            if not np.array_equal(actual, arrays[branch + '_effective_poses']):
                raise RuntimeError('Native action normalization changed')
        initial = torch.from_numpy(arrays['initial']).to(agent.device)
        masks = {specification['selected_view']: torch.from_numpy(arrays['mask']).to(agent.device)}
        states = [_prepare_branch(agent, arrays[b + '_requested_poses'], condition, history, noise,
            NEUTRAL_INSTRUCTION, 50) for b in ('replay', 'hold')]
        source = specification['fixed_state_source']
        original_fixed = load_fixed_state(source['path'], source['sha256'], source['tensor_manifest'], specification['selected_view'])
        precision_fixed = load_artifact(reference_dir, reference['state_snapshot'])
        record['fixed_scheduler_restore'] = []
        for b, state in enumerate(states):
            state['sample'] = original_fixed[f'branch{b}_current_latent'].to(agent.device)
            record['fixed_scheduler_restore'].append(initialize_fixed_scheduler(state['scheduler'], state['sample'], 30, source['sigma']))
        index = 30; timestep = states[0]['scheduler'].timesteps[index]
        sigma = float(states[0]['scheduler'].sigmas[index]); prediction_type = states[0]['scheduler'].config.prediction_type
        if sigma != reference['sigma'] or prediction_type != 'v_prediction':
            raise RuntimeError('Pinned scheduler coefficient changed')
        record['sigma'] = sigma; record['prediction_type'] = prediction_type
        record['euler_clean_coefficients'] = list(euler_clean_coefficients(sigma, prediction_type))
        def forward_decode(branch, sample):
            with torch.no_grad():
                prediction = _model_output(agent, states[branch], sample, timestep); counts['model_forwards'] += 1
                clean = predict_clean_latent(sample, prediction, sigma, prediction_type)
                video = _selected_video(agent.model.pipeline.vae, clean, masks); counts['selected_view_decodes'] += len(masks)
            return prediction, clean, video
        def save(label, tensors):
            path = output / (label + '.pt')
            if path.exists(): raise FileExistsError('Artifact already exists')
            cpu = {key: value.detach().cpu().contiguous() for key, value in tensors.items()}
            torch.save(cpu, path)
            return {'path': path.name, 'sha256': sha(path), 'tensors': {key: tensor_fingerprint(value) for key, value in cpu.items()}}
        clean = []; videos = []; snapshot = {}
        for b, state in enumerate(states):
            prediction, current_clean, video = forward_decode(b, state['sample'])
            clean.append(current_clean); videos.append(video)
            snapshot.update({f'branch{b}_current_latent': state['sample'], f'branch{b}_model_output': prediction, f'branch{b}_clean': current_clean})
            snapshot.update({f'branch{b}_decoded_view{v}': value for v, value in video.items()})
        record['state_snapshot'] = save('fixed_state', snapshot)
        record['forward_vs_precision_reference'] = {key: tensor_comparison(precision_fixed[key], value) for key, value in snapshot.items()}
        record['forward_vs_original_fixed_state'] = {key: tensor_comparison(original_fixed[key], value) for key, value in snapshot.items()}
        require_exact(record['forward_vs_precision_reference'], 'Fresh forward differs from pinned precision state')
        require_exact(record['forward_vs_original_fixed_state'], 'Fresh forward differs from original fixed state')
        checkpoint('fresh_forward_identity_gate_passed')
        def state_checks():
            checks = {str(j): {'current_latent_unchanged': tensor_fingerprint(other['sample']) == record['state_snapshot']['tensors'][f'branch{j}_current_latent'],
                'scheduler_step_index': other['scheduler'].step_index, 'sigma': float(other['scheduler'].sigmas[index])} for j, other in enumerate(states)}
            if any(not v['current_latent_unchanged'] or v['scheduler_step_index'] != index or v['sigma'] != sigma for v in checks.values()):
                raise RuntimeError('Clone diagnostic changed fixed state or scheduler')
            return checks
        gradients = {}
        def forbidden_forward(_): raise RuntimeError('Detached gradient unexpectedly called the model')
        for b, state in enumerate(states):
            loaded = {}; gradients[b] = {mode: {} for mode in MODES}; entries = {}
            for objective in ('anchor', 'pair', 'combined'):
                entry = reference['branches'][str(b)]['denoiser'][objective]['artifact']
                native = load_artifact(reference_dir, entry)
                native = {key: value.to(agent.device) for key, value in native.items()}
                if native['clean_gradient'].dtype != torch.float32 or native['direct_gradient'].dtype != state['sample'].dtype:
                    raise ValueError('Saved gradient native dtype differs')
                reconstructed = staged_latent_gradient(state['sample'], clean[b], native['clean_gradient'], forbidden_forward,
                    sigma, prediction_type, 'stop_gradient_denoiser')
                if not torch.equal(reconstructed, native['direct_gradient'].float()):
                    raise RuntimeError('Existing detached mode differs from saved direct gradient')
                if not torch.equal((native['direct_gradient'] + native['model_gradient']).float(), native['latent_gradient']):
                    raise RuntimeError('Saved full gradient does not reconstruct natively')
                if not torch.equal(native['model_output'], snapshot[f'branch{b}_model_output']):
                    raise RuntimeError('Gradient forward differs from fresh fixed state')
                gradients[b]['exact_current_step'][objective] = native['latent_gradient']
                gradients[b]['stop_gradient_denoiser'][objective] = reconstructed
                loaded.update({objective + '_' + key: value for key, value in native.items()})
                entries[objective] = entry
            record['branches'][str(b)] = {'reference_gradient_artifacts': entries,
                'saved_gradient_artifact': save(f'b{b}_saved_gradients', loaded),
                'stop_mode_reconstructs_saved_direct_exact': True, 'full_mode_reconstructs_native_sum_exact': True,
                'mode_geometry': {objective: gradient_geometry(gradients[b]['exact_current_step'][objective], gradients[b]['stop_gradient_denoiser'][objective]) for objective in OBJECTIVES},
                'state_checks': state_checks()}
        checkpoint('saved_derivative_identity_gate_passed')
        with torch.no_grad():
            before_losses = {key: float(value) for key, value in _loss_terms(videos[0], videos[1], initial, masks, 1., 1.).items()}
        record['before_losses'] = before_losses
        corrected_videos = {}; probe_by_id = {}
        for b, state in enumerate(states):
            exact = gradients[b]['exact_current_step']
            for objective in OBJECTIVES:
                for mode in MODES:
                    mode_gradients = gradients[b][mode]
                    for step in STEP_SIZES:
                        budget(); probe_id = probe_identifier(b, objective, mode, step); record['current_stage'] = probe_id
                        def evaluate_updated(updated):
                            prediction, updated_clean, updated_video = forward_decode(b, updated)
                            with torch.no_grad():
                                paired = list(videos); paired[b] = updated_video
                                losses = {key: float(value) for key, value in _loss_terms(paired[0], paired[1], initial, masks, 1., 1.).items()}
                            return losses, {'model_output': prediction, 'clean': updated_clean,
                                **{f'decoded_view{view}': value for view, value in updated_video.items()}}
                        response, tensors = clone_response(state['sample'], mode_gradients[objective], evaluate_updated, before_losses,
                            exact['anchor'], exact['pair'], exact['combined'], step, .001)
                        response['objective'] = objective; response['state_checks'] = state_checks()
                        artifact_tensors = {'original_latent': state['sample'],
                            **{f'other_branch_decoded_view{view}': value for view, value in videos[1-b].items()}, **tensors}
                        probe = {'probe_id': probe_id, 'branch': b, 'objective': objective, 'gradient_mode': mode,
                            'step_size': step, 'trust_ratio': .001, 'response': response,
                            'active_objective': 'anchor' if objective == 'anchor' else 'total',
                            'mode_first_order_predicted_changes': projected_changes(tensors['realized_delta_fp32'], mode_gradients['anchor'],
                                mode_gradients['pair'], mode_gradients['combined'], mode_gradients[objective]),
                            'artifact': save(probe_id, artifact_tensors)}
                        counts['clone_responses'] += 1
                        record['probes'].append(probe); probe_by_id[probe_id] = probe
                        corrected_videos[probe_id] = {v: tensors[f'decoded_view{v}'] for v in masks}
                        checkpoint(probe_id + '_saved')
                        if mode == 'exact_current_step' and step == .001:
                            old = reference['branches'][str(b)]['responses'][objective]
                            old_tensors = load_artifact(reference_dir, old['artifact'])
                            if set(old_tensors) != set(artifact_tensors): raise RuntimeError('Precision response tensor keys differ')
                            comparisons = {key: tensor_comparison(old_tensors[key], value) for key, value in artifact_tensors.items()}
                            probe['reference_precision_bridge'] = require_reference_response(response, old, comparisons)
                            checkpoint(probe_id + '_precision_bridge_passed')
        for objective in OBJECTIVES:
            for mode in MODES:
                for step in STEP_SIZES:
                    budget(); ids = [probe_identifier(b, objective, mode, step) for b in (0, 1)]
                    with torch.no_grad():
                        losses = {key: float(value) for key, value in _loss_terms(corrected_videos[ids[0]], corrected_videos[ids[1]], initial, masks, 1., 1.).items()}
                    predictions = {family: {key: sum(probe_by_id[i][family][key] for i in ids) for key in probe_by_id[ids[0]][family]}
                        for family in ('mode_first_order_predicted_changes',)}
                    predictions['exact_first_order_predicted_changes'] = {key: sum(probe_by_id[i]['response']['first_order_predicted_changes'][key] for i in ids)
                        for key in probe_by_id[ids[0]]['response']['first_order_predicted_changes'] if key != 'used_gradient_objective'}
                    record['paired_responses'].append({'objective': objective, 'gradient_mode': mode, 'step_size': step,
                        'trust_ratio': .001, 'active_objective': 'anchor' if objective == 'anchor' else 'total',
                        'source_probe_ids': ids, 'losses': loss_changes(before_losses, losses), **predictions,
                        'state_checks': state_checks(), 'model_calls_added': 0, 'derived_only': True,
                        'note': 'Recompute paired loss from both independently corrected videos; do not sum single-branch pair losses'})
                    counts['paired_derived_rows'] += 1
        record['final_state_checks'] = state_checks()
        record['state_denoiser_evaluations'] = [state['denoiser_evaluations'] for state in states]
        if counts != {'new_decoder_vjps': 0, 'new_denoiser_vjps': 0, 'model_forwards': 18,
                'selected_view_decodes': 18, 'clone_responses': 16, 'paired_derived_rows': 8} or record['state_denoiser_evaluations'] != [9, 9]:
            raise RuntimeError('Diagnostic evaluation counts differ from protocol')
        record['status'] = 'completed'; checkpoint('all_prespecified_responses_complete')
    except BaseException as exc:
        record['status'] = 'budget_exhausted' if isinstance(exc, SoftBudgetExceeded) else 'interrupted' if isinstance(exc, InterruptedError) else 'failed'
        record['reason'] = repr(exc); record['traceback'] = traceback.format_exc()
        if record.get('received_signal'): record['failure_category'] = 'signal_interruption_during_' + record.get('current_stage', 'unknown_stage')
        raise
    finally:
        if agent is not None and before is not None:
            try:
                from causal_guidance.backbone.ctrl_world_adapter import frozen_state_digest
                after = frozen_state_digest(agent.model); record['frozen_state_after_sha256'] = after
                record['frozen_state_unchanged'] = before == after
                record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(); record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
                if before != after: record.update(status='failed', reason='Frozen model changed')
            except BaseException as exc: record.update(status='failed', frozen_state_check_error=repr(exc))
        record['sources_unchanged'] = (all(path.is_file() and sha(path) == sources[str(path.relative_to(ROOT))] for path in paths)
            and source_digest(ROOT) == record['launch_source_digest'])
        if not record['sources_unchanged']: record.update(status='failed', reason='Executed sources or protocol changed')
        try:
            record['reference_inputs_unchanged'] = plan(config) == specification
            if not record['reference_inputs_unchanged']: record.update(status='failed', reason='Pinned reference inputs changed')
        except BaseException as exc:
            record.update(status='failed', reference_inputs_unchanged=False, reference_input_check_error=repr(exc))
        record['finished_utc'] = utc(); checkpoint()
    print(json.dumps({'run_id': record['run_id'], 'status': record['status'], 'measurement_counts': counts}), flush=True)
    if record['status'] != 'completed':
        raise RuntimeError('Gradient-mode diagnostic did not complete: ' + record['status'])


if __name__ == '__main__': main()
