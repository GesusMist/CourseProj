"""Export only revised-mask generation and matched unguided scores; no inference."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import sys
from statistics import mean

sys.path.insert(0, '/tmp/cs689_score_export_deps_20261130')
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / 'results/analysis/user_background_new_generation_20261130'
OUT = ROOT / 'results/analysis/current_score_export_20261130/CS689Zhengzhong_new_mask_scores_20261130.xlsx'
METRICS = ('Dobs', 'pair_gap', 'R0', 'Dself')
METHODS = ('M0', 'B_anchor', 'M2_full', 'M2_quarter')
LABELS = {'M0': 'Ctrl-World unguided (M0)', 'B_anchor': 'Independent anchoring',
          'M2_full': 'Anchoring + full pairing', 'M2_quarter': 'Anchoring + quarter pairing'}
CASES = ('official_899_start8', 'official_1799_start23', 'official_18599_start14')
SCOPES = ('both_external_equal', 'external_0', 'external_1')
EXPECTED_MASK = 'fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
EXPECTED_SUMMARY = 'e3c40cf5113d9036478a5cabf36adc85d8b22672a63f5d832f0851e11125bb8c'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def rows(name):
    with (DATA / name).open(newline='') as f:
        return list(csv.DictReader(f))
def included(r):
    return ((r['generation'] == 'new' and r['method'] in METHODS[1:]) or
            (r['generation'] == 'reused_M0' and r['method'] == 'M0'))
def evidence(method): return 'Reused unguided outputs' if method == 'M0' else 'New user-mask guidance'
def nums(r): return [float(r[m]) for m in METRICS]

checks = 0
def check(ok, message):
    global checks
    checks += 1
    if not ok: raise AssertionError(message)
def close(a, b, message): check(math.isclose(a, b, rel_tol=0, abs_tol=1e-14), message)

check(not OUT.exists(), 'Refuse to overwrite an existing score workbook')
pins = read(DATA / 'output_hashes.json')
for name in ('summary.json', 'per_unit.csv', 'aggregates.csv'):
    check(sha(DATA / name) == pins[name], f'Source hash: {name}')
check(sha(DATA / 'summary.json') == EXPECTED_SUMMARY, 'Frozen summary')
mask_path = ROOT / 'annotations/user_background_20261130/manifest.json'
check(sha(mask_path) == EXPECTED_MASK, 'Exact user mask manifest')
check(read(DATA / 'summary.json')['mask_manifest_sha256'] == EXPECTED_MASK, 'Evaluation mask identity')
audit_paths = [HERE / name for name in ('independent_new_summary_verification.json', 'independent_new_generation_verification.json')]
for p in audit_paths:
    obj = read(p)
    check(obj['status'] == 'passed' and not obj.get('problems'), f'Passed audit: {p.name}')

units = [r for r in rows('per_unit.csv') if included(r)]
aggregates = [r for r in rows('aggregates.csv') if included(r)]
check(len(units) == 72 and len(aggregates) == 12, 'Filtered result counts')
check(len({r['record_id'] for r in units}) == 24, '18 new pairs plus six reused M0 pairs')
lookup = {(r['case_id'], int(r['seed']), r['method'], r['view_scope']): r for r in units}
check(len(lookup) == 72, 'No duplicate scientific rows')
aggregate_lookup = {(r['method'], r['view_scope']): r for r in aggregates}
for method in METHODS:
    for case in CASES:
        for seed in (0, 1):
            for scope in SCOPES:
                r = lookup[(case, seed, method, scope)]
                check(all(math.isfinite(v) and 0 <= v <= 1 for v in nums(r)), 'Finite RGB MAE')
                check(r['generation'] == ('reused_M0' if method == 'M0' else 'new'), 'No previous-guidance methods')
            for m in METRICS:
                close(float(lookup[(case, seed, method, SCOPES[0])][m]),
                      mean(float(lookup[(case, seed, method, s)][m]) for s in SCOPES[1:]), 'Equal camera mean')
    for scope in SCOPES:
        a = aggregate_lookup[(method, scope)]
        check(int(a['cases']) == 3 and int(a['case_seed_units']) == 6, 'Aggregate sample size')
        for m in METRICS:
            recomputed = mean(mean(float(lookup[(case, seed, method, scope)][m]) for seed in (0, 1)) for case in CASES)
            close(float(a[m]), recomputed, 'Recomputed aggregate')

wb = Workbook()
wb.remove(wb.active)
wb.properties.title = 'CS689: new user-mask scores and Ctrl-World baseline'
wb.properties.subject = 'Verified development results, November 30, 2026'
wb.properties.creator = 'CS689 project score export'
NAVY, TEAL, LIGHT, GRAY = '17324D', '186C72', 'EAF3F5', '526171'
expected_cells = {}

def sheet(name, title, subtitle, widths):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    last = get_column_letter(len(widths))
    for row, text, size, height in [(1, title, 19, 34), (2, subtitle, 11, 44)]:
        ws.merge_cells(f'A{row}:{last}{row}')
        ws.cell(row, 1, text)
        ws.cell(row, 1).font = Font(name='Calibri', size=size, bold=(row == 1), color=NAVY if row == 1 else GRAY)
        ws.cell(row, 1).alignment = Alignment(vertical='center', wrap_text=True)
        ws.row_dimensions[row].height = height
    for i, width in enumerate(widths, 1): ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = 'C5'
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = 'landscape'
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_options.horizontalCentered = True
    ws.oddFooter.center.text = 'CS689 | User-mask scores | Page &P of &N'
    return ws

def table(ws, start, headers, data, name, formats=None):
    for c, val in enumerate(headers, 1):
        cell = ws.cell(start, c, val)
        cell.fill = PatternFill('solid', fgColor=NAVY)
        cell.font = Font(name='Calibri', bold=True, color='FFFFFF')
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[start].height = 32
    for i, row in enumerate(data, start + 1):
        for j, val in enumerate(row, 1):
            cell = ws.cell(i, j, val)
            cell.font = Font(name='Calibri', size=11, color=NAVY)
            cell.alignment = Alignment(vertical='center', wrap_text=isinstance(val, str))
            if isinstance(val, float): cell.number_format = (formats or {}).get(j, '0.000000000')
            expected_cells[(ws.title, cell.coordinate)] = val
        ws.row_dimensions[i].height = 32
    ref = f'A{start}:{get_column_letter(len(headers))}{start + len(data)}'
    t = Table(displayName=name, ref=ref)
    t.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2', showRowStripes=True)
    ws.add_table(t)
    return start + len(data)

def note(ws, row, text, height=38):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ws.max_column)
    cell = ws.cell(row, 1, text)
    cell.font = Font(name='Calibri', size=11, color=GRAY)
    cell.alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[row].height = height

summary = sheet('Summary', 'New background-mask scores',
    '3 development inputs × 2 seeds; both external cameras weighted equally. All scores use the user-drawn masks returned November 30, 2026.',
    [36, 19, 19, 19, 19, 29])
summary_rows = [[LABELS[m], *nums(aggregate_lookup[(m, SCOPES[0])]), evidence(m)] for m in METHODS]
table(summary, 4, ['Method', 'Background error Dobs ↓', 'Paired disagreement ↓', 'Initial error R0 ↓', 'Temporal change Dself', 'Prediction source'], summary_rows, 'MainScores')
note(summary, 10, 'Scores are mean absolute RGB differences on a 0–1 scale. Dself measures within-video change; smaller does not establish better action prediction.')
note(summary, 11, 'M0 uses six saved unguided Ctrl-World outputs, rescored on the same new masks. All methods share sequence-safe decoding. These are our measurements, not published paper scores.', 42)
note(summary, 12, 'New guided runs use both user masks during generation. Previous-mask guided runs and technical controls are excluded. The clips contain five frames: one second of playback, four future frames scored.', 42)
summary.cell(14, 1, 'Relative changes in the mean (%)').font = Font(name='Calibri', size=14, bold=True, color=NAVY)
comparisons = []
for ref in ('M0', 'B_anchor'):
    for method in METHODS[1:]:
        if method == ref: continue
        a, b = aggregate_lookup[(method, SCOPES[0])], aggregate_lookup[(ref, SCOPES[0])]
        comparisons.append([LABELS[method], LABELS[ref], *[(float(a[m]) / float(b[m]) - 1) for m in METRICS]])
table(summary, 16, ['Method', 'Compared with', 'Dobs change', 'Pair-gap change', 'R0 change', 'Dself change'], comparisons, 'RelativeChanges', {3: '+0.0000%;-0.0000%;0.0000%', 4: '+0.0000%;-0.0000%;0.0000%', 5: '+0.0000%;-0.0000%;0.0000%', 6: '+0.0000%;-0.0000%;0.0000%'})
note(summary, 23, 'Negative percentages mean smaller values. Changes are ratios of aggregate means, not averages of per-unit percentage changes. R0, Dobs and Dself are separate, non-additive statistics.', 42)
summary.print_area = 'A1:F23'
summary.page_setup.fitToHeight = 1

case_ws = sheet('Per case', 'Scores by input', 'Each row averages seeds 0 and 1, with equal weighting of the two external cameras. Input windows are not necessarily independent physical scenes.', [29, 36, 12, 20, 20, 20, 20])
case_rows = []
for case in CASES:
    for method in METHODS:
        case_rows.append([case, LABELS[method], 2, *[mean(float(lookup[(case, seed, method, SCOPES[0])][m]) for seed in (0, 1)) for m in METRICS]])
table(case_ws, 4, ['Input', 'Method', 'Seeds', 'Dobs', 'Pair gap', 'R0', 'Dself'], case_rows, 'CaseScores')

seed_ws = sheet('Per seed', 'Scores by input and seed', '24 scientific pairs: 18 generated with the new masks and six reused unguided baselines. Each row equally averages the two external cameras.', [29, 11, 36, 20, 20, 20, 20])
seed_rows = [[case, seed, LABELS[method], *nums(lookup[(case, seed, method, SCOPES[0])])] for case in CASES for seed in (0, 1) for method in METHODS]
table(seed_ws, 4, ['Input', 'Seed', 'Method', 'Dobs', 'Pair gap', 'R0', 'Dself'], seed_rows, 'SeedScores')

camera_ws = sheet('Per camera', 'Scores by input, seed and camera', 'Each camera is normalized by its own selected pixels. Only the two external cameras are evaluated; no wrist-camera scores are included.', [29, 10, 36, 18, 20, 20, 20, 20])
camera_rows = [[case, seed, LABELS[method], 'External ' + str(view), *nums(lookup[(case, seed, method, f'external_{view}')])] for case in CASES for seed in (0, 1) for method in METHODS for view in (0, 1)]
table(camera_ws, 4, ['Input', 'Seed', 'Method', 'Camera', 'Dobs', 'Pair gap', 'R0', 'Dself'], camera_rows, 'CameraScores')

notes_ws = sheet('Definitions and sources', 'Definitions and source records', 'This workbook only rearranges verified results. No new inference or model evaluation was performed for this export.', [36, 95, 70])
notes = [
 ('Dobs', 'Mean absolute RGB difference between future generated frames and the observed input image, averaged over replay and hold branches.', 'Lower means closer background appearance to the observed input.'),
 ('Pair gap', 'Mean absolute RGB difference between replay and hold branches at matched future frames.', 'Lower means closer branch agreement; both branches can still be wrong.'),
 ('R0', 'Mean absolute RGB difference between generated frame zero and the observed input image, averaged over branches.', 'Measures initial generated appearance error.'),
 ('Dself', 'Mean absolute RGB difference between future frames and their own generated frame zero, averaged over branches.', 'Lower means less temporal change; a frozen video also scores zero.'),
 ('Frames and aggregation', 'Future frames are slots 1–4; slot 0 is excluded from Dobs, pair gap and Dself means. Normalize within each camera; average cameras equally, then seeds within input, then inputs equally.', 'Scores are not pixel displacement or physical motion. R0 + Dself is not Dobs.'),
 ('Ctrl-World baseline', 'Unguided M0; six previously saved predictions rescored using the exact same user masks. One fresh technical M0 bridge exactly reproduced one unit.', 'The baseline is not six new replications. Common sequence-safe decoding is used in every method.'),
 ('Independent anchoring', 'Anchor weight 1; effective paired-consistency weight 0.', 'Generated using both new external-camera masks.'),
 ('Full pairing', 'Anchor weight 1; paired-consistency weight 1.', 'Generated using both new external-camera masks.'),
 ('Quarter pairing', 'Anchor weight 1; paired-consistency weight 0.25.', 'Generated using both new external-camera masks.'),
 ('Scope', '3 development input windows × 2 seeds; 18 new guided pairs plus six reused M0 pairs. Technical controls are excluded from averages.', 'The other 12 reviewed inputs have not been regenerated with the new guidance masks.'),
 ('Interpretation', 'Descriptive development results with user-selected background regions. The masks were selected after outputs and source footage were available.', 'No validated action-accuracy, independent-scene generalization or held-out result is claimed.'),
 ('Export filter', "generation = new for B_anchor/M2_full/M2_quarter; generation = reused_M0 for M0.", 'No previous-mask score or previous-mask guided prediction is included.'),
 ('Run', 'user_background_20261130_b02a3f53072aa9706699', 'Completed Slurm job 3289324; outputs and derived arithmetic independently audited.'),
]
table(notes_ws, 4, ['Item', 'Definition / record', 'Interpretation / scope'], notes, 'MetricDefinitions')
for row in range(5, 18): notes_ws.row_dimensions[row].height = 58
sources = [DATA / 'aggregates.csv', DATA / 'per_unit.csv', DATA / 'summary.json', DATA / 'output_hashes.json', mask_path, *audit_paths, Path(__file__)]
source_rows = [[str(p.relative_to(ROOT)), sha(p), 'Verified source' if p != Path(__file__) else 'Workbook export script'] for p in sources]
table(notes_ws, 20, ['Project-relative source path', 'SHA-256', 'Role'], source_rows, 'SourceRecords')
for row in range(21, 29): notes_ws.row_dimensions[row].height = 56
for ws in wb:
    ws.sheet_properties.outlinePr.summaryRight = False
    ws.print_title_rows = '1:4'
    if ws.title != 'Summary': ws.print_area = ws.dimensions

OUT.parent.mkdir(parents=True, exist_ok=True)
wb.save(OUT)
reopened = load_workbook(OUT, data_only=True)
check(reopened.sheetnames == ['Summary', 'Per case', 'Per seed', 'Per camera', 'Definitions and sources'], 'Workbook sheet inventory')
for (name, coord), wanted in expected_cells.items():
    got = reopened[name][coord].value
    if isinstance(wanted, float): close(got, wanted, f'Workbook value {name}!{coord}')
    else: check(got == wanted, f'Workbook value {name}!{coord}')
for ws in reopened:
    for row in ws:
        for cell in row:
            check(cell.data_type != 'f', 'All scores stored as numeric values, no uncalculated formulas')
check((len(summary_rows), len(case_rows), len(seed_rows), len(camera_rows)) == (4, 12, 24, 48), 'Scientific row counts')
for p in sources[:-1]:
    check(sha(p) == next(r[1] for r in source_rows if r[0] == str(p.relative_to(ROOT))), 'Source unchanged after export')
report = {'status': 'passed', 'checks': checks, 'artifact': str(OUT.relative_to(ROOT)), 'artifact_bytes': OUT.stat().st_size, 'artifact_sha256': sha(OUT),
          'cases': list(CASES), 'seeds': [0, 1], 'summary_rows': 4, 'per_case_rows': 12, 'per_seed_rows': 24, 'per_camera_rows': 48,
          'mask_manifest_sha256': EXPECTED_MASK, 'new_guided_pairs': 18, 'reused_unguided_pairs': 6, 'previous_guidance_rows_included': 0,
          'checks_performed': ['Frozen source and mask hashes', 'Passing independent source audits', 'Exact cohort and exclusion filter', 'Recomputed camera/seed/case means', 'XLSX reload and every exported table cell', 'Source files unchanged'],
          'source_hashes': {r[0]: r[1] for r in source_rows}}
(OUT.parent / 'current_scores_export_verification.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: v for k, v in report.items() if k != 'source_hashes'}, indent=2))
