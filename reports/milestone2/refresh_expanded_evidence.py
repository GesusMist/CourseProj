#!/usr/bin/env python3
"""Copy completed expanded-study evidence into the local report bundle.

This copies and hashes existing records only. It performs no model execution,
changes no immutable run, and does not create human review declarations.
"""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

registry = read(REPORT/'case_atlas/campaigns.json')
assert len(registry['campaigns']) == 7, 'Final expanded bundle requires seven declared campaigns'
files = []
def copy(source, destination):
    source = ROOT/source
    target = REPORT/destination
    assert source.is_file(), 'Missing declared evidence: %s' % source
    digest = sha(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    assert sha(target) == digest and sha(source) == digest
    entry={'source':str(source.relative_to(ROOT)), 'report_path':str(target.relative_to(REPORT)), 'sha256':digest}
    if str(destination) == 'tables/expanded_comparison.tex':
        original=target.with_name('expanded_comparison_source.tex')
        shutil.copy2(source,original)
        files.append({'source':str(source.relative_to(ROOT)), 'report_path':str(original.relative_to(REPORT)), 'sha256':digest})
        body=target.read_text(); assert body.count('Campaign & Pairs & Windows') == 1
        target.write_text(body.replace('Campaign & Pairs & Windows','Campaign & Pairs & Inputs'))
        entry.update({'source_sha256':digest,'sha256':sha(target),'transformation':'Display-only header Windows to Inputs; mixed recorded windows and initial snapshots. Numerical values unchanged.'})
    files.append(entry)

for campaign in registry['campaigns']:
    folder = Path(campaign['analysis_summary']).parent
    base = Path('evidence/expanded')/campaign['campaign_id']
    for name in ['summary.json','pair_metrics.csv','paired_contrast_units.csv','paired_contrast_scenes.csv','guidance_step_traces.csv','freeze_controls.csv']:
        copy(folder/name, base/name)
    for name in ['assistant_visual_review_summary.json','figures/blinded_review/assistant_visual_review.json']:
        if (ROOT/folder/name).is_file():
            copy(folder/name,base/name)

sources = {
    'docs/environment/campaign_comparison/campaign_comparison.json':'evidence/campaign_comparison.json',
    'docs/environment/case_atlas_validation.json':'evidence/expanded/case_atlas_validation.json',
    'docs/environment/expanded_report_scientific_audit.json':'evidence/expanded/scientific_audit.json',
    'docs/environment/expanded_report_visual_review.json':'evidence/expanded/visual_review.json',
    'reports/milestone2/case_atlas/presentation_visual_review.json':'evidence/expanded/presentation_visual_review.json',
    'docs/environment/all_campaign_metric_crosschecks.json':'evidence/expanded/all_campaign_metric_crosschecks.json',
    'docs/environment/campaign_comparison/campaign_comparison.csv':'evidence/campaign_comparison.csv',
    'docs/environment/campaign_comparison/campaign_comparison.tex':'tables/expanded_comparison.tex',
    'docs/environment/pilot_matrix_validation.json':'evidence/expanded/baseline_validation.json',
    'docs/environment/recorded_expansion_validation.json':'evidence/expanded/recorded_expansion_validation.json',
    'docs/environment/recorded_expansion_metric_crosscheck.json':'evidence/expanded/recorded_expansion_metric_crosscheck.json',
    'docs/environment/initial_snapshot_validation.json':'evidence/expanded/initial_snapshot_validation.json',
    'docs/environment/initial_snapshot_metric_crosscheck.json':'evidence/expanded/initial_snapshot_metric_crosscheck.json',
    'docs/environment/strength_analysis/summary.json':'evidence/expanded/strength_summary.json',
    'docs/environment/strength_analysis/campaign_validation.json':'evidence/expanded/strength_validation.json',
    'docs/environment/strength_analysis/first_step_gradient_comparisons.csv':'evidence/expanded/strength_first_gradients.csv',
    'docs/environment/strength_input_and_forward_match.json':'evidence/expanded/strength_input_and_forward_match.json',
    'docs/environment/gradient_repeat_storage_audit.json':'evidence/expanded/gradient_repeat_storage_audit.json',
    'docs/environment/strength_analysis/strength_sensitivity.pdf':'figures/strength_sensitivity.pdf',
    'docs/environment/repeat_comparison/summary.json':'evidence/expanded/repeat_comparison.json',
    'docs/environment/repeat_comparison/campaign_validation.json':'evidence/expanded/repeat_validation.json',
    'docs/environment/repeat_comparison/repeat_reproducibility_details.json':'evidence/expanded/repeat_reproducibility_details.json',
    'docs/environment/repeat_comparison/repeat_forward_array_hash_checks.json':'evidence/expanded/repeat_forward_array_hash_checks.json',
    'docs/environment/repeat_comparison/first_step_gradient_comparisons.csv':'evidence/expanded/repeat_first_gradients.csv',
    'docs/environment/repeat_comparison/paired_output_differences.csv':'evidence/expanded/repeat_output_differences.csv',
    'docs/environment/repeat_comparison/compact_figures/figure_manifest.json':'evidence/expanded/repeat_figure_manifest.json',
    'docs/environment/repeat_comparison/compact_figures/output_comparison_compact.pdf':'figures/output_comparison_compact.pdf',
    'docs/environment/schedule_comparison/summary.json':'evidence/expanded/schedule_comparison.json',
    'docs/environment/schedule_validation.json':'evidence/expanded/schedule_validation_standalone.json',
    'docs/environment/schedule_metric_crosscheck.json':'evidence/expanded/schedule_metric_crosscheck.json',
    'docs/environment/schedule_source_plan_precheck.json':'evidence/expanded/schedule_source_plan_precheck.json',
    'docs/environment/schedule_comparison/campaign_validation.json':'evidence/expanded/schedule_validation.json',
    'docs/environment/factual_mask_audit/combined/summary.json':'evidence/expanded/factual_mask_audit.json',
    'docs/environment/factual_mask_audit/combined/cases.csv':'evidence/expanded/factual_mask_audit_cases.csv',
    'docs/environment/expanded_final_cpu_validation.json':'evidence/expanded_final_cpu_validation.json',
    'docs/environment/expanded_final_unit_validation.txt':'evidence/expanded_final_unit_validation.txt',
    'docs/environment/expanded_final_integration_validation.txt':'evidence/expanded_final_integration_validation.txt',
    'docs/environment/job_accounting.json':'evidence/expanded_job_accounting.json',
    'docs/environment/expanded_input_visual_review.json':'evidence/expanded/input_visual_review.json',
    'annotations/expanded_review/cohort.json':'evidence/expanded/recorded_cohort.json',
    'annotations/exploratory_initials/cohort.json':'evidence/expanded/initial_snapshot_cohort.json',
    'reports/milestone2/case_atlas/campaigns.json':'evidence/expanded/campaigns.json',
}
for source, target in sources.items():
    copy(Path(source),Path(target))
# All additional schedule-reference comparisons are supporting evidence, never a
# second independent campaign. Copy only existing machine-readable diagnostics.
for folder in sorted((ROOT/'docs/environment').glob('schedule*')):
    if folder.is_dir() and folder.name != 'schedule_comparison':
        for path in sorted(folder.glob('*.json')) + sorted(folder.glob('*.csv')):
            copy(path.relative_to(ROOT),Path('evidence/expanded')/folder.name/path.name)
for name in ['repeat_resource_adjustment.json','schedule_reference_sensitivity.json']:
    path=ROOT/'docs/environment'/name
    if path.is_file(): copy(path.relative_to(ROOT),Path('evidence/expanded')/name)
comparison=read(REPORT/'evidence/campaign_comparison.json')
manifest={'kind':'verified_expanded_report_evidence_copies',
          'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'registry_sha256':sha(REPORT/'case_atlas/campaigns.json'),
          'collector_sha256':sha(Path(__file__)),
          'files':files,
          'human_output_review':'unreviewed',
          'author_review_required':True,
          'historical_baseline':'baseline_checkpoint/',
          'scope':'Separate completed development campaigns; no cross-campaign pooled efficacy estimate.'}
(REPORT/'evidence/expanded_bundle_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
print(json.dumps({'copied_files':len(files),'registry_campaigns':len(registry['campaigns'])}))
