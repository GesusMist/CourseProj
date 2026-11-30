#!/usr/bin/env python3
"""Plot only a complete, passing strict weight-matrix audit; never run a model.

All six case/seed differences and descriptive means are exported without
confidence intervals or assumptions of independent physical scenes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

CASES = ('official_899_start8', 'official_1799_start23', 'official_18599_start14')
IDENTITIES = tuple((case, seed) for case in CASES for seed in (0, 1))
ROLES = (('weight_zero_pair', 0.), ('weight_quarter', .25), ('weight_baseline', 1.))
METRICS = ('background_drift_mean', 'pair_background_difference')
MANIFEST_SHA = '6767e68238de56d70889ad09864f4f1e561169dbe43187f5a86eda09b14e7655'
PREFIX = 'strict_pair_weight_study'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), 'Missing or nonfinite plotted metric')
    return float(value)


def close(a, b):
    return math.isclose(number(a), number(b), rel_tol=1e-10, abs_tol=1e-14)


def validate_and_extract(report, *, synthetic_self_test=False):
    """Fail closed on a partial audit or inconsistent identity/contrast records."""
    require(report.get('status') == 'passed', 'A completed passing matrix audit is required')
    require(report.get('holdout_consumed') is False, 'The figure is restricted to development inputs')
    if report.get('synthetic_self_test'):
        require(synthetic_self_test, 'Synthetic fixtures cannot produce research figures')
    require(report.get('cache_manifest_sha256') == MANIFEST_SHA, 'The prespecified six-input manifest differs')
    require(re.fullmatch('[0-9a-f]{64}', report.get('script_sha256', '')) is not None,
            'Audit-script SHA256 provenance is missing')
    runs = report.get('runs', {})
    require(set(runs) == {'prior_sentinel', *(role for role, _ in ROLES)},
            'Final baseline, active-zero, quarter, and prior-sentinel audits are required')
    sources = set()
    for role, _ in ROLES:
        run = runs[role]
        validation = run.get('artifact_validation', {})
        require(run.get('role') == role and validation.get('status') == 'completed'
                and validation.get('artifact_validation') == 'passed', 'Incomplete artifact audit: ' + role)
        require(validation.get('pairs') == (18 if role == 'weight_baseline' else 6),
                'Wrong completed pair count: ' + role)
        require(validation.get('frozen_state_unchanged') is True,
                'Missing frozen-weight artifact evidence: ' + role)
        require([(item['case_id'], item['seed']) for item in run.get('inputs', [])] == list(IDENTITIES),
                'Missing, duplicated, or reordered cached units: ' + role)
        for field in ('run_sha256', 'source_digest', 'launch_config_sha256'):
            require(re.fullmatch('[0-9a-f]{64}', run.get(field, '')) is not None,
                    'Missing run provenance: ' + role + '/' + field)
        sources.add(run['source_digest'])
    require(len(sources) == 1, 'All three plotted campaigns must share executable source')
    controls = report.get('controls', {})
    bridge = controls.get('prior_sentinel_numerical_bridge', {})
    require(set(bridge) == {'M0', 'B_anchor', 'M2'} and all(x.get('exact_equal') is True for x in bridge.values()),
            'The strict sentinel numerical bridge did not pass')
    recovery = controls.get('all_six_active_zero_recoveries', {})
    require(set(recovery) == {case + '_seed' + str(seed) for case, seed in IDENTITIES}
            and all(x.get('exact_equal') is True for x in recovery.values()),
            'All six active-zero recovery controls must pass')
    require(bool(controls.get('zero_campaign_invariants')) and bool(controls.get('quarter_campaign_invariants')),
            'Cross-campaign scientific-invariance audits are missing')

    raw = {}
    for row in report.get('metric_rows', []):
        key = (row['campaign_role'], row['case_id'], row['seed'], row['method'])
        require(key not in raw, 'Duplicate metric identity')
        raw[key] = row
    expected = {(role, case, seed, method) for role, _ in ROLES for case, seed in IDENTITIES
                for method in (('M0', 'B_anchor', 'M2') if role == 'weight_baseline' else ('M2',))}
    require(set(raw) == expected and len(raw) == 30, 'Final audit must contain all 30 prespecified paired runs')
    contrasts = report.get('alpha_contrasts', {})
    contrast_rows = contrasts.get('per_case_seed', [])
    contrast_map = {(row['role'], row['case_id'], row['seed']): row for row in contrast_rows}
    require(len(contrast_rows) == len(contrast_map) == 18
            and set(contrast_map) == {(role, case, seed) for role, _ in ROLES for case, seed in IDENTITIES},
            'All 18 individual M2-versus-anchor contrasts are required')
    means = contrasts.get('descriptive_case_mean', [])
    mean_map = {row['role']: row for row in means}
    require(len(means) == len(mean_map) == 3 and set(mean_map) == {role for role, _ in ROLES},
            'Three descriptive case-mean records are required')

    plotted = []
    for category, (role, weight) in enumerate(ROLES):
        for metric in METRICS:
            units = []
            for index, (case, seed) in enumerate(IDENTITIES):
                candidate = raw[(role, case, seed, 'M2')]
                anchor = raw[('weight_baseline', case, seed, 'B_anchor')]
                contrast = contrast_map[(role, case, seed)]
                require(candidate['pair_weight'] == contrast['pair_weight'] == weight, 'Wrong pair-weight label')
                view = 1 if case == CASES[0] else 0
                require(candidate['selected_view'] == anchor['selected_view'] == view, 'Selected camera changed')
                m2, baseline = number(candidate['metrics'][metric]), number(anchor['metrics'][metric])
                delta = m2 - baseline
                require(close(delta, contrast['M2_minus_B_anchor'][metric]), 'Stored contrast disagrees with audited metrics')
                require(weight != 0 or delta == 0., 'Exact active-zero recovery must have zero metric contrast')
                point = dict(kind='case_seed', metric=metric, campaign_role=role, pair_weight=weight,
                    case_id=case, seed=seed, selected_view=view, windows=1, case_seed_units=1,
                    x_position=category + (-.21, -.14, -.07, .07, .14, .21)[index], m2_metric=m2,
                    anchor_metric=baseline, m2_minus_anchor=delta)
                units.append(point); plotted.append(point)
            # Explicit equal-window weighting after averaging each window's two seeds.
            def mean_field(field):
                return math.fsum(math.fsum(row[field] for row in units if row['case_id'] == case) / 2.
                                 for case in CASES) / 3.
            delta = mean_field('m2_minus_anchor')
            declared = mean_map[role]
            require(declared.get('pair_weight') == weight and declared.get('windows') == 3
                    and declared.get('case_seed_units') == 6, 'Descriptive mean has the wrong scope')
            require(close(delta, declared['M2_minus_B_anchor'][metric]), 'Descriptive mean disagrees with individual values')
            plotted.append(dict(kind='descriptive_mean', metric=metric, campaign_role=role, pair_weight=weight,
                case_id='', seed='', selected_view='', windows=3, case_seed_units=6, x_position=category,
                m2_metric=mean_field('m2_metric'), anchor_metric=mean_field('anchor_metric'), m2_minus_anchor=delta))
    return plotted


def export(audit_path, output_dir):
    audit_path = Path(audit_path).resolve()
    audit_bytes = audit_path.read_bytes()
    audit_sha = hashlib.sha256(audit_bytes).hexdigest()
    report = json.loads(audit_bytes)
    rows = validate_and_extract(report)
    # No output is created until the complete final audit has passed every gate.
    output_dir = Path(output_dir).resolve()
    names = [PREFIX + extension for extension in ('.png', '.pdf', '.svg', '_plotted.csv', '_provenance.json')]
    require(not any((output_dir / name).exists() for name in names), 'Figure outputs already exist; preserve or version them')
    output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = dict(zip(CASES, ('#0072B2', '#D55E00', '#009E73')))
    labels = dict(zip(CASES, ('899/start8', '1799/start23', '18599/start14')))
    markers = {0: 'o', 1: '^'}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
                         'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
        fig.subplots_adjust(left=.09, right=.985, bottom=.24, top=.77, wspace=.30)
        titles = ('Background drift (primary)', 'Between-branch background disagreement')
        for axis, metric, title in zip(axes, METRICS, titles):
            chosen = [row for row in rows if row['metric'] == metric]
            axis.axhline(0., color='#333333', linewidth=1., linestyle='--', zorder=1)
            for row in chosen:
                if row['kind'] == 'case_seed':
                    axis.scatter(row['x_position'], row['m2_minus_anchor'], s=42,
                        marker=markers[row['seed']], color=colors[row['case_id']],
                        edgecolor='white', linewidth=.45, zorder=3)
                else:
                    axis.scatter(row['x_position'], row['m2_minus_anchor'], s=76, marker='D',
                                 color='#111111', edgecolor='white', linewidth=.8, zorder=4)
            axis.set_title(title, fontsize=11, pad=10)
            axis.set_xlabel('Pair weight (anchor weight = 1)')
            axis.set_ylabel('Δ mean absolute RGB difference')
            axis.set_xticks([0., 1., 2.], ['0', '0.25', '1'])
            axis.set_xlim(-.35, 2.35)
            axis.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3), useMathText=True)
            values = [row['m2_minus_anchor'] for row in chosen]
            low, high = min(0., min(values)), max(0., max(values))
            span = high - low
            margin = .14 * span if span > 0 else 1e-6
            axis.set_ylim(low - margin, high + margin)
            axis.grid(axis='y', color='#dddddd', linewidth=.6, zorder=0)
        handles = [Line2D([], [], marker='o', linestyle='none', color=colors[case], label=labels[case]) for case in CASES]
        handles += [Line2D([], [], marker=markers[seed], linestyle='none', color='#777777', label=f'Seed {seed}') for seed in (0, 1)]
        handles += [Line2D([], [], marker='D', linestyle='none', color='#111111', label='Descriptive mean')]
        fig.suptitle('M2 minus strict independent anchoring', fontsize=15, y=.98)
        fig.text(.5, .925, 'Exploratory development · 3 windows × 2 seeds · lower is better', ha='center', fontsize=10)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .89), ncol=6, frameon=False, fontsize=9)
        fig.text(.09, .12, 'All six case/seed units shown. Means average seeds within each window, then weight the three windows equally.', fontsize=9)
        fig.text(.09, .08, 'Weight categories are equally spaced; horizontal offsets separate points. Dashed zero = strict anchoring. No confidence intervals.', fontsize=9)
        fig.text(.09, .035, 'Audit SHA256: ' + audit_sha[:16] + '…  |  Plotted values and full provenance accompany these figures.', fontsize=8, color='#555555')
        with tempfile.TemporaryDirectory(prefix='.weight_plot_', dir=output_dir) as temporary:
            stage = Path(temporary)
            for extension in ('.png', '.pdf', '.svg'):
                fig.savefig(stage / (PREFIX + extension), dpi=300, facecolor='white')
            plt.close(fig)
            provenance_rows = []
            for row in rows:
                candidate = report['runs'][row['campaign_role']]
                anchor = report['runs']['weight_baseline']
                provenance_rows.append({**row, 'audit_sha256': audit_sha,
                    'matrix_source_digest': candidate['source_digest'], 'candidate_run_sha256': candidate['run_sha256'],
                    'candidate_launch_config_sha256': candidate['launch_config_sha256'], 'anchor_run_sha256': anchor['run_sha256']})
            with (stage / (PREFIX + '_plotted.csv')).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(provenance_rows[0]))
                writer.writeheader(); writer.writerows(provenance_rows)
            provenance = dict(audit_path=str(audit_path), audit_sha256=audit_sha, audit_script_sha256=report['script_sha256'],
                generator_path=str(Path(__file__).resolve()), generator_sha256=sha(Path(__file__)),
                cache_manifest_sha256=MANIFEST_SHA, matplotlib_version=matplotlib.__version__,
                metrics=list(METRICS), pair_weights=[weight for _, weight in ROLES], windows=3, case_seed_units=6,
                individual_points_per_panel=18, descriptive_means_per_panel=3, plotted_csv_rows=len(rows),
                mean_definition='Equal-window mean after averaging the two seeds within each window',
                x_axis='Equally spaced weight categories; fixed horizontal offsets separate six case/seed units',
                uncertainty_intervals='None', physical_scene_independence_claimed=False, holdout_consumed=False,
                input_runs={role: report['runs'][role] for role, _ in ROLES},
                outputs={name: dict(sha256=sha(stage / name), bytes=(stage / name).stat().st_size) for name in names[:-1]})
            (stage / names[-1]).write_text(json.dumps(provenance, indent=2) + '\n')
            require(sha(audit_path) == audit_sha, 'Audit changed during figure generation')
            for name in names:
                require(not (output_dir / name).exists(), 'Output appeared during export; refusing overwrite')
                os.replace(stage / name, output_dir / name)
    return dict(status='exported', audit_sha256=audit_sha, output_dir=str(output_dir), files=names)


def self_test():
    """Structural arithmetic fixtures only; no figures or model-result files."""
    fixture = dict(status='passed', synthetic_self_test=True, holdout_consumed=False,
        cache_manifest_sha256=MANIFEST_SHA, script_sha256='a' * 64, runs={'prior_sentinel': {}}, controls={}, metric_rows=[])
    for role, weight in ROLES:
        fixture['runs'][role] = dict(role=role, run_sha256='b' * 64, source_digest='c' * 64,
            launch_config_sha256='d' * 64, inputs=[dict(case_id=case, seed=seed) for case, seed in IDENTITIES],
            artifact_validation=dict(status='completed', artifact_validation='passed',
                pairs=18 if role == 'weight_baseline' else 6, holdout_consumed=False, frozen_state_unchanged=True))
        for index, (case, seed) in enumerate(IDENTITIES):
            for method in (('M0', 'B_anchor', 'M2') if role == 'weight_baseline' else ('M2',)):
                value = .01 + (index + 1) * .001 * weight if method == 'M2' else .01
                fixture['metric_rows'].append(dict(campaign_role=role, case_id=case, seed=seed, method=method,
                    pair_weight=weight, selected_view=1 if case == CASES[0] else 0,
                    metrics={metric: value for metric in METRICS}))
    fixture['controls'] = dict(prior_sentinel_numerical_bridge={method: {'exact_equal': True} for method in ('M0', 'B_anchor', 'M2')},
        all_six_active_zero_recoveries={case + '_seed' + str(seed): {'exact_equal': True} for case, seed in IDENTITIES},
        zero_campaign_invariants={'fixture': True}, quarter_campaign_invariants={'fixture': True})
    fixture['alpha_contrasts'] = dict(per_case_seed=[], descriptive_case_mean=[])
    for role, weight in ROLES:
        values = []
        for index, (case, seed) in enumerate(IDENTITIES):
            delta = (.01 + (index + 1) * .001 * weight) - .01
            values.append(delta)
            fixture['alpha_contrasts']['per_case_seed'].append(dict(role=role, pair_weight=weight, case_id=case, seed=seed,
                                                                  M2_minus_B_anchor={metric: delta for metric in METRICS}))
        fixture['alpha_contrasts']['descriptive_case_mean'].append(dict(role=role, pair_weight=weight, windows=3,
            case_seed_units=6, M2_minus_B_anchor={metric: math.fsum(values) / 6 for metric in METRICS}))
    assert len(validate_and_extract(fixture, synthetic_self_test=True)) == 42
    for change in ('production_fixture', 'missing_quarter', 'failed_zero', 'duplicate_row', 'wrong_mean', 'nonfinite'):
        altered = copy.deepcopy(fixture)
        if change == 'missing_quarter': altered['runs'].pop('weight_quarter')
        elif change == 'failed_zero': next(iter(altered['controls']['all_six_active_zero_recoveries'].values()))['exact_equal'] = False
        elif change == 'duplicate_row': altered['metric_rows'].append(altered['metric_rows'][0])
        elif change == 'wrong_mean': altered['alpha_contrasts']['descriptive_case_mean'][0]['M2_minus_B_anchor'][METRICS[0]] = 1.
        elif change == 'nonfinite': altered['metric_rows'][0]['metrics'][METRICS[0]] = float('nan')
        try:
            validate_and_extract(altered, synthetic_self_test=change != 'production_fixture')
        except ValueError:
            pass
        else:
            raise AssertionError('Figure gate accepted invalid fixture: ' + change)
    return dict(self_test='passed', fixture_scope='Synthetic arithmetic only; no plotted model data', files_created=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        require(args.audit is None and args.output_dir is None, 'Self-test does not accept research paths')
        print(json.dumps(self_test(), indent=2)); return
    require(args.audit is not None and args.output_dir is not None, 'Provide --audit and --output-dir')
    print(json.dumps(export(args.audit, args.output_dir), indent=2))


if __name__ == '__main__':
    main()
