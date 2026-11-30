#!/usr/bin/env python3
"""Strict, bounded full-rollout controls on one immutable development input.

Reuses the historical sampler and artifact format. No observation encoding,
new noise generation, training, held-out inputs, or historical file changes.
Submission and the transition from precision diagnostics remain externally gated.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
from causal_guidance.utils.provenance import atomic_json, digest_json, source_digest
from diagnose_guidance import configure_launch_environment, verify_launch_snapshot, sha, utc

POLICY = 'strict_rollout_20261128'
REFERENCE = 'pilot_a7a01624017344a5e44d'
CASE = 'official_899_start8'
INPUT_SHA = '203228a92525ff37b8318fa381a62390f1b65455299f15e41a75f9d80bc09ec8'
RUN_SHA = '466df11c12259a90fabf29ade8368cafc206111d8784fec57f3f73c39fab1e91'
PROVENANCE_SHA = '1e738e746de3894ac1585f1ca9e8021b4e7ba71fea877eee88053835bf27c6e1'
COHORT = 'annotations/validated_review/cohort.json'
ROLES = ('sentinel', 'process_repeat', 'zero_pair')
WEIGHT_POLICY = 'strict_weight_study_20261128'
WEIGHT_ROLES = {'weight_baseline': 1.0, 'weight_zero_pair': 0.0, 'weight_quarter': 0.25}
WEIGHT_CASES = ['official_899_start8', 'official_1799_start23', 'official_18599_start14']
WEIGHT_MANIFEST = 'configs/milestone2/strict_weight_cache_20261128.json'
WEIGHT_MANIFEST_SHA = '6767e68238de56d70889ad09864f4f1e561169dbe43187f5a86eda09b14e7655'


def validate_configuration(config):
    role = config.get('control_role')
    weight_study = role in WEIGHT_ROLES
    if role not in ROLES and not weight_study:
        raise ValueError('Unknown strict rollout control role')
    required = dict(active_phase=2, split='dev', stage='pilot', experiment='locality_pilot',
        budget_policy=WEIGHT_POLICY if weight_study else POLICY,
        numerical_mode='strict_deterministic', cublas_workspace_config=':4096:8',
        case_ids=WEIGHT_CASES if weight_study else [CASE], seeds=[0, 1] if weight_study else [0],
        cohort=COHORT, reference_campaign=REFERENCE, reference_run_sha256=RUN_SHA,
        phase2_gpu_hours_cap=14.0,
        host_memory='24G', gpu_type='a100', cleanup_reserve_seconds=90,
        submission_preflight_path=f'docs/environment/further_study_20261128/strict_{role}_preflight.json')
    required.update(dict(cache_manifest=WEIGHT_MANIFEST, cache_manifest_sha256=WEIGHT_MANIFEST_SHA)
                    if weight_study else dict(reference_inputs_sha256=INPUT_SHA,
                                              reference_provenance_sha256=PROVENANCE_SHA))
    for key, value in required.items():
        if config.get(key) != value:
            raise ValueError('Strict rollout changes a pinned setting: ' + key)
    if any(type(seed) is not int for seed in config['seeds']):
        raise ValueError('Seeds must be integer identities')
    methods = (['M0', 'B_anchor', 'M2'] if role == 'weight_baseline' else ['M2']) if weight_study else (
        ['B_anchor', 'M2'] if role == 'zero_pair' else ['M0', 'B_anchor', 'M2'])
    pair_weight = WEIGHT_ROLES[role] if weight_study else (0. if role == 'zero_pair' else 1.)
    guidance = dict(guidance_steps=[30, 40, 45], step_size=.001, trust_ratio=.001,
                    anchor_weight=1., pair_weight=pair_weight,
                    gradient_mode='exact_current_step')
    if config.get('methods') != methods or config.get('guidance') != guidance:
        raise ValueError('Strict rollout methods/order or guidance differ from the control design')
    hours = float(config.get('gpu_walltime_hours', 0))
    soft = float(config.get('soft_budget_seconds', 0))
    if not math.isfinite(hours) or not 0 < hours <= .5:
        raise ValueError('Strict rollout reservation is bounded to thirty minutes')
    if not math.isfinite(soft) or not 0 < soft <= 1500 or soft + 120 > hours * 3600:
        raise ValueError('Strict rollout needs a bounded soft deadline and walltime margin')
    return role


def plan_weight_study(config):
    """Prespecified six-input development matrix, separate from sentinel policy."""
    import numpy as np
    from validate_pilot_artifacts import verify_inputs
    manifest_path = ROOT / WEIGHT_MANIFEST
    if sha(manifest_path) != WEIGHT_MANIFEST_SHA:
        raise ValueError('Pinned six-input cache manifest changed')
    manifest = json.loads(manifest_path.read_text())
    reference = ROOT / 'results/milestone2' / REFERENCE
    if sha(reference / 'run.json') != RUN_SHA or manifest.get('reference_run_sha256') != RUN_SHA:
        raise ValueError('Pinned baseline run changed')
    baseline = json.loads((reference / 'run.json').read_text())
    if baseline.get('status') != 'completed' or baseline.get('frozen_state_unchanged') is not True:
        raise ValueError('Baseline must be completed with unchanged frozen weights')
    if (manifest.get('reference_campaign') != REFERENCE or manifest.get('split') != 'dev'
            or manifest.get('heldout_consumed') is not False):
        raise ValueError('Cache manifest has an invalid source or split')
    cohort_hash = sha(ROOT / COHORT)
    if cohort_hash != baseline['cohort_sha256'] or cohort_hash != manifest.get('cohort_sha256'):
        raise ValueError('Pinned historical cohort changed')
    cohort = json.loads((ROOT / COHORT).read_text())
    cohort = cohort['cases'] if isinstance(cohort, dict) else cohort
    indexed = {case['case_id']: case for case in cohort}
    expected = [(case, seed) for case in WEIGHT_CASES for seed in (0, 1)]
    entries = manifest.get('cases', [])
    if [(item.get('case_id'), item.get('seed')) for item in entries] != expected:
        raise ValueError('Cache manifest must contain exactly the six ordered identities')
    units = []
    for item in entries:
        case_id, seed = item['case_id'], item['seed']
        case = indexed[case_id]
        unit = reference / 'inputs' / f'{case_id}_seed{seed}'
        if (sha(unit / 'inputs.npz') != item['inputs_sha256']
                or sha(unit / 'provenance.json') != item['provenance_sha256']):
            raise ValueError('Pinned cached unit changed: ' + unit.name)
        provenance = json.loads((unit / 'provenance.json').read_text())
        if provenance.get('case') != case or item['selected_view'] != case['selected_view']:
            raise ValueError('Cached cohort/camera identity changed')
        if sha(ROOT / case['mask_path']) != case['mask_sha256']:
            raise ValueError('Reviewed mask changed')
        mask = np.load(ROOT / case['mask_path'], allow_pickle=False) > 0
        _, matched = verify_inputs(reference.resolve(), case, seed, mask)
        if matched != item['matched_inputs']:
            raise ValueError('Cache manifest matched-input hashes differ')
        units.append(dict(case_id=case_id, seed=seed, reference=str(reference.resolve()),
            inputs=str(unit.resolve()), inputs_sha256=item['inputs_sha256'],
            reference_provenance_sha256=item['provenance_sha256'], reference_run_sha256=RUN_SHA,
            selected_view=case['selected_view'], matched_inputs=matched))
    return dict(status='planned', control_role=config['control_role'], cases=WEIGHT_CASES,
        seeds=[0, 1], methods=config['methods'], pairs=6 * len(config['methods']), units=units,
        reference=str(reference.resolve()), reference_run_sha256=RUN_SHA,
        cache_manifest=WEIGHT_MANIFEST, cache_manifest_sha256=WEIGHT_MANIFEST_SHA,
        cohort_sha256=cohort_hash, reference_frozen_state_sha256=baseline['frozen_state_sha256'],
        holdout_consumed=False, observation_encodings=0, noise_draws=0,
        numerical_mode='strict_deterministic', maximum_allocated_seconds=config['gpu_walltime_hours'] * 3600,
        soft_budget_seconds=config['soft_budget_seconds'], cleanup_reserve_seconds=90)


def plan(config):
    role = validate_configuration(config)
    if role in WEIGHT_ROLES:
        return plan_weight_study(config)
    reference = ROOT / 'results/milestone2' / REFERENCE
    unit = reference / 'inputs' / (CASE + '_seed0')
    for path, expected in ((reference / 'run.json', RUN_SHA), (unit / 'inputs.npz', INPUT_SHA),
                           (unit / 'provenance.json', PROVENANCE_SHA)):
        if sha(path) != expected:
            raise ValueError('Pinned baseline record/input changed: ' + path.name)
    baseline = json.loads((reference / 'run.json').read_text())
    provenance = json.loads((unit / 'provenance.json').read_text())
    if baseline.get('status') != 'completed' or baseline.get('frozen_state_unchanged') is not True:
        raise ValueError('Baseline must be completed with unchanged frozen weights')
    if sha(ROOT / COHORT) != baseline['cohort_sha256']:
        raise ValueError('Historical cohort changed')
    cohort = json.loads((ROOT / COHORT).read_text())
    cases = cohort['cases'] if isinstance(cohort, dict) else cohort
    selected = [case for case in cases if case.get('case_id') == CASE]
    if len(selected) != 1 or selected[0] != provenance.get('case') or selected[0]['selected_view'] != 1:
        raise ValueError('Cached case/camera differs from the reviewed historical cohort')
    case = selected[0]
    if sha(ROOT / case['mask_path']) != case['mask_sha256']:
        raise ValueError('Reviewed mask changed')
    import numpy as np
    from validate_pilot_artifacts import verify_inputs
    mask = np.load(ROOT / case['mask_path'], allow_pickle=False) > 0
    _, matched = verify_inputs(reference.resolve(), case, 0, mask)
    return dict(status='planned', control_role=role, cases=[CASE], seeds=[0], methods=config['methods'],
        pairs=len(config['methods']), reference=str(reference.resolve()), inputs=str(unit.resolve()),
        inputs_sha256=INPUT_SHA, reference_run_sha256=RUN_SHA, reference_provenance_sha256=PROVENANCE_SHA,
        cohort_sha256=baseline['cohort_sha256'], selected_view=1, matched_inputs=matched,
        reference_frozen_state_sha256=baseline['frozen_state_sha256'],
        holdout_consumed=False, observation_encodings=0, noise_draws=0,
        numerical_mode='strict_deterministic', maximum_allocated_seconds=config['gpu_walltime_hours'] * 3600,
        soft_budget_seconds=config['soft_budget_seconds'], cleanup_reserve_seconds=90)


def prepare_cached_inputs(agent, specification, folder):
    """Copy validated baseline arrays exactly and restore their model tensors."""
    import numpy as np
    import torch
    from validate_pilot_artifacts import verify_inputs
    source = Path(specification['inputs'])
    input_sha = specification.get('inputs_sha256', INPUT_SHA)
    provenance_sha = specification.get('reference_provenance_sha256', PROVENANCE_SHA)
    seed = specification.get('seed', 0)
    case_id = specification.get('case_id', CASE)
    if sha(source / 'inputs.npz') != input_sha or sha(source / 'provenance.json') != provenance_sha:
        raise ValueError('Pinned cached inputs changed after planning')
    provenance = json.loads((source / 'provenance.json').read_text())
    case = provenance['case']
    if case.get('case_id') != case_id or source.name != f'{case_id}_seed{seed}':
        raise ValueError('Cached unit identity changed after planning')
    if sha(ROOT / case['mask_path']) != case['mask_sha256']:
        raise ValueError('Cached mask changed after planning')
    mask = np.load(ROOT / case['mask_path'], allow_pickle=False) > 0
    arrays, matched = verify_inputs(Path(specification['reference']), case, seed, mask)
    restored = {}
    for key in ('condition_latents', 'history_latents', 'raw_noise'):
        restored[key] = torch.from_numpy(arrays[key]).to(agent.device, agent.dtype)
        if not np.array_equal(restored[key].float().cpu().numpy(), arrays[key]):
            raise ValueError('Cached model input is not exactly representable in the model dtype: ' + key)
    controls = {branch: arrays[branch + '_requested_poses'] for branch in ('replay', 'hold')}
    for branch, requested in controls.items():
        actual = agent.normalize_bound(requested, agent.state_p01, agent.state_p99)
        if not np.array_equal(actual, arrays[branch + '_effective_poses']):
            raise ValueError('Native action normalization differs from cached baseline')
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / 'inputs.npz', folder / 'inputs.npz')
    if sha(folder / 'inputs.npz') != input_sha:
        raise RuntimeError('Copied baseline input archive differs')
    provenance.update(cached_from_campaign=REFERENCE, cached_source_run_sha256=RUN_SHA,
        cached_source_provenance_sha256=provenance_sha, observation_reencoded=False, noise_resampled=False)
    atomic_json(folder / 'provenance.json', provenance)
    return dict(condition=restored['condition_latents'], history=restored['history_latents'],
        noise=restored['raw_noise'], initial=arrays['initial'], mask=arrays['mask'], controls=controls,
        arrays=arrays, matched=matched, encoding_seed=provenance['encoding_seed'],
        noise_seed=provenance['noise_seed'], original_instruction=provenance['original_instruction']), case


def compare_zero_pair(anchor_folder, paired_folder):
    """Active anchoring must survive the zero-pair M2 path exactly."""
    import numpy as np
    from run_pilot import hash_array
    checks = {}
    for filename in ('arrays.npz', 'gradient_evidence.npz'):
        with np.load(anchor_folder / filename, allow_pickle=False) as left, np.load(paired_folder / filename, allow_pickle=False) as right:
            if set(left.files) != set(right.files):
                raise RuntimeError('Zero-pair comparison has different saved-array keys')
            checks[filename] = {key: hash_array(left[key]) == hash_array(right[key]) for key in left.files}
    diagnostics = []
    for folder in (anchor_folder, paired_folder):
        data = json.loads((folder / 'guidance_diagnostics.json').read_text())
        data.pop('method', None)
        data.pop('denoising_seconds', None)
        diagnostics.append(data)
    checks['scientific_diagnostics_equal'] = diagnostics[0] == diagnostics[1]
    checks['passed'] = checks['scientific_diagnostics_equal'] and all(
        all(values.values()) for key, values in checks.items() if isinstance(values, dict))
    return checks


def executed_sources_unchanged(root, manifest, launch_digest):
    return source_digest(root) == launch_digest and all(
        (root / name).is_file() and sha(root / name) == digest for name, digest in manifest.items())


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args(argv)
    import yaml
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = yaml.safe_load(config_path.read_text())
    if not args.plan:
        if not os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('Strict rollout requires a Slurm allocation')
        verify_launch_snapshot(config_path)
        configure_launch_environment(config)
    specification = plan(config)
    if args.plan:
        print(json.dumps(specification, indent=2)); return
    code_hash = source_digest(ROOT)
    identifier = digest_json(dict(config=config, source=code_hash, cohort=specification['cohort_sha256']))[:20]
    output = Path(os.environ['PROJECT_STORAGE']) / 'results/milestone2' / ('strict_pilot_' + identifier)
    output.mkdir(parents=True, exist_ok=False)
    paths = sorted((ROOT / 'src').rglob('*.py')) + sorted((ROOT / 'scripts').rglob('*.py'))
    units = specification.get('units', [specification])
    paths += [config_path, ROOT / COHORT, ROOT / 'scripts/env_paths.sh',
              ROOT / 'scripts/activate_env.sh', ROOT / 'slurm/strict_pilot.sbatch']
    for unit_specification in units:
        provenance = json.loads((Path(unit_specification['inputs']) / 'provenance.json').read_text())
        paths.append(ROOT / provenance['case']['mask_path'])
    if 'cache_manifest' in specification:
        paths.append(ROOT / specification['cache_manifest'])
    sources = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    record = dict(status='running', run_id=output.name, config=config, specification=specification,
        source_digest=code_hash, cohort_sha256=specification['cohort_sha256'], source_manifest=sources,
        launch_source_digest=os.environ['DIAGNOSTIC_EXPECTED_SOURCE_DIGEST'],
        launch_config_sha256=os.environ['DIAGNOSTIC_EXPECTED_CONFIG_SHA256'],
        evidence_type='model_locality_pilot', started_utc=utc(), slurm_job_id=os.environ['SLURM_JOB_ID'],
        host=socket.gethostname(), precision='bfloat16', pairs=[], checks={}, holdout_consumed=False,
        startup_timing={}, current_stage='source_snapshot', observation_encodings=0, noise_draws=0)
    atomic_json(output / 'run.json', record)
    atomic_json(output / 'source_manifest.json', sources)

    def checkpoint(stage=None):
        if stage:
            record['current_stage'] = stage
        record['elapsed_seconds'] = time.monotonic() - started
        atomic_json(output / 'run.json', record)
        if stage:
            print(json.dumps(dict(stage=stage, elapsed_seconds=record['elapsed_seconds'])), flush=True)

    def startup(stage):
        record['startup_timing'][stage] = dict(elapsed_seconds=time.monotonic() - started, utc=utc())
        checkpoint(stage)

    def budget():
        if time.monotonic() - started > config['soft_budget_seconds'] - config['cleanup_reserve_seconds']:
            raise TimeoutError('Soft deadline reached; completed artifacts preserved')

    def interrupted(signum, frame):
        record['received_signal'] = signum
        record['signal_received_utc'] = utc()
        record['signal_stage'] = record['current_stage']
        atomic_json(output / 'signal.json', {key: record[key] for key in ('received_signal', 'signal_received_utc', 'signal_stage')})
        raise InterruptedError('Signal ' + str(signum))

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    agent = None
    before = None
    try:
        with tarfile.open(output / 'source_snapshot.tar.gz', 'w:gz') as archive:
            archived = set()
            for top in ('src', 'scripts', 'configs', 'protocols'):
                for path in sorted((ROOT / top).rglob('*')):
                    if path.is_file() and '__pycache__' not in path.parts and path != ROOT / 'configs/local.yaml':
                        name = str(path.relative_to(ROOT)); archive.add(path, arcname=name); archived.add(name)
            for path in paths:
                name = str(path.relative_to(ROOT))
                if name not in archived:
                    archive.add(path, arcname=name); archived.add(name)
        startup('runtime_import_started')
        import numpy as np
        import torch
        import mediapy
        import imageio_ffmpeg
        from causal_guidance.backbone.ctrl_world_adapter import load_native_agent, frozen_state_digest
        from run_pilot import execute_pair
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if not torch.cuda.is_available():
            raise RuntimeError('No allocated CUDA device')
        random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        record['torch'] = torch.__version__
        record['gpu'] = torch.cuda.get_device_name()
        record['numerical_backend'] = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
            cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            float32_matmul_precision=torch.get_float32_matmul_precision(), cuda_runtime=torch.version.cuda,
            cudnn_version=torch.backends.cudnn.version(), cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
        assets = Path(os.environ['PROJECT_STORAGE']) / 'assets'
        budget(); startup('model_load_started')
        agent, _ = load_native_agent(dict(upstream_path=str(ROOT / 'third_party/Ctrl-World'),
            svd_model_path=str(assets / 'stabilityai--stable-video-diffusion-img2vid'),
            clip_model_path=str(assets / 'openai--clip-vit-base-patch32'),
            checkpoint_path=str(assets / 'yjguo--Ctrl-World/checkpoint-10000.pt'), steps=50))
        startup('model_constructed')
        record['model_loading_seconds'] = (record['startup_timing']['model_constructed']['elapsed_seconds']
                                          - record['startup_timing']['model_load_started']['elapsed_seconds'])
        before = frozen_state_digest(agent.model)
        record['frozen_state_sha256'] = before
        if before != specification['reference_frozen_state_sha256']:
            raise RuntimeError('Model differs from pinned frozen baseline')
        record['scheduler_config'] = dict(agent.model.pipeline.scheduler.config)
        record['environment_lock_sha256'] = sha(ROOT / 'docs/environment/requirements.lock.txt')
        budget(); startup('frozen_model_verified')
        for unit_specification in units:
            budget()
            case_id, seed = unit_specification.get('case_id', CASE), unit_specification.get('seed', 0)
            unit_name = f'{case_id}_seed{seed}'
            inputs, case = prepare_cached_inputs(agent, unit_specification, output / 'inputs' / unit_name)
            checkpoint('cached_inputs_restored_without_encoding_or_noise_sampling_' + unit_name)
            for method in config['methods']:
                budget()
                name = unit_name + '_' + method
                record['pairs'].append(name)
                checkpoint('rollout_' + name)
                execute_pair(agent, inputs, case, seed, method, config['guidance'], output / name,
                    dict(source_digest=code_hash, experiment_id=output.name, slurm_job_id=os.environ['SLURM_JOB_ID'],
                         gpu=record['gpu'], stage='pilot', human_output_review='unreviewed'))
                checkpoint('completed_' + name)
            if config['control_role'] == 'zero_pair':
                check = compare_zero_pair(output / (unit_name + '_B_anchor'), output / (unit_name + '_M2'))
                record['checks']['active_zero_pair_vs_anchor'] = check
                if not check['passed']:
                    raise RuntimeError('Active zero-pair M2 differs from anchoring')
            del inputs
            torch.cuda.empty_cache()
        record['status'] = 'completed'
    except BaseException as exc:
        record.update(status='interrupted' if isinstance(exc, InterruptedError) else 'budget_exhausted' if isinstance(exc, TimeoutError) else 'failed',
                      reason=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if agent is not None and before is not None:
            try:
                from causal_guidance.backbone.ctrl_world_adapter import frozen_state_digest
                record['current_stage'] = 'final_frozen_state_check'
                after = frozen_state_digest(agent.model)
                record['frozen_state_after_sha256'] = after
                record['frozen_state_unchanged'] = before == after
                if before != after:
                    record.update(status='failed', reason='Frozen weights changed')
            except BaseException as exc:
                record.update(status='failed', frozen_state_check_error=repr(exc))
        record['sources_unchanged'] = executed_sources_unchanged(ROOT, sources, record['launch_source_digest'])
        if not record['sources_unchanged']:
            record.update(status='failed', reason='Executed source/configuration changed during rollout')
        record['finished_utc'] = utc()
        checkpoint()
        print(json.dumps(dict(status=record['status'], output=str(output))), flush=True)
    if record['status'] != 'completed':
        raise RuntimeError('Strict rollout failed its final integrity checks')


if __name__ == '__main__':
    main()
