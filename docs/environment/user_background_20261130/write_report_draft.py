"""Build the historical portion of the working research report from verified tables."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
S=json.loads((ROOT/'results/analysis/user_background_20261130/summary.json').read_text())
T=json.loads((ROOT/'results/analysis/user_background_20261130/temporal_diagnostic/summary.json').read_text())
def table(group):
 rows=[r for r in S['aggregates'] if r['group']==group and r['mask_version']=='user' and r['view_scope']=='both_external_equal']
 labels={'M0':'Unguided (M0)','B_anchor':'Independent anchoring','M2_full':'Full pairing + anchoring','M2_pair_quarter':'Quarter pairing + anchoring'}
 rows.sort(key=lambda r:list(labels).index(r['method']))
 return '\n'.join(['| Method | Background error (Dobs) | Paired disagreement |','|---|---:|---:|']+[f"| {labels[r['method']]} | {r['drift_mean']:.9f} | {r['pair_gap']:.9f} |" for r in rows])
rows=list(csv.DictReader((ROOT/'docs/environment/user_background_20261130/historical_case_summary.csv').open()))
by={}
for r in rows:by.setdefault(r['case_id'],{})[r['method']]=r
cases=['| Input | Seeds | M0 error | Anchor error | Full-pair error | Anchor disagreement | Full-pair disagreement |','|---|---:|---:|---:|---:|---:|---:|']
for cid,mm in sorted(by.items()):
 a,b,c=mm['M0'],mm['B_anchor'],mm['M2']
 cases.append(f"| `{cid}` | {a['seed_count']} | {float(a['both_views_drift']):.7f} | {float(b['both_views_drift']):.7f} | {float(c['both_views_drift']):.7f} | {float(b['both_views_pair_gap']):.7f} | {float(c['both_views_pair_gap']):.7f} |")
temporal=['| Historical strict method | Initial appearance error (R0) | Error from observed image (Dobs) | Change from generated first frame (Dself) |','|---|---:|---:|---:|']
for r in T['aggregates']:
 if r['campaign']=='strict_matrix' and r['branch']=='branch_mean' and r['view_scope']=='both_external_equal':
  temporal.append(f"| {r['method_label']} | {r['R0']:.8f} | {r['Dobs']:.8f} | {r['Dself']:.8f} |")
assert len(cases)==17 and len(temporal)==6
report='''# User-selected background study — November 30, 2026

Your regions now define evaluation for all 15 existing development inputs. The earlier large percentage penalties for pairing mostly shrink across these broader regions. This changes the interpretation of the old scores; the saved videos are unchanged. A separate new generation experiment tests the regions inside the guidance itself.

**Working status:** historical rescoring and temporal diagnostics are verified; job 3289324 is running. New-generation conclusions and final accounting await its native-output audit.

## What the project tests

A frozen video model predicts three robot-camera views after a sequence of actions. Given the same starting image and random noise, one branch replays recorded actions and another holds the initial action state. Independent anchoring penalizes selected background pixels departing from the observed starting image. Pairing adds a penalty for differences between those pixels in the two action branches. We test whether that added penalty helps preserve background appearance. Low background error alone does not establish correct robot actions.

## How your selections were used

All 18 nonempty drawings were imported pixel for pixel. For each repeated episode, its first **marked** input supplies the same camera-specific masks for the other windows. First marked does not mean earliest chronological frame. No mask was shifted, eroded, tracked, or redrawn: 18 direct drawings plus 12 copies give 30 masks for 15 inputs.

| First marked input | Inputs receiving the same camera masks |
|---|---|
| `official_899_start8` | `official_899_start18`, `official_899_start113` |
| `official_1799_start23` | `official_1799_start6`, `official_1799_start14` |
| `official_18599_start14` | `official_18599_start1`, `official_18599_start10` |

Masks cover 33.98–80.66% of their images. Seven nonempty drawings retain the editor's original draft status; your instruction authorizes using them without inventing reviewed timestamps. The selections followed access to outputs and source footage, so this remains exploratory development evidence. They are user-selected candidate background areas; their being unaffected by every action throughout each horizon has not been independently established.

The [original return](../artifacts/CS689_marked_background_regions.json), [mask manifest](../annotations/user_background_20261130/manifest.json), and [contact sheets](../annotations/user_background_20261130/contact_sheets/) preserve all geometry, coverage, and propagation records.

## Updated evaluation of saved predictions

**Background error (Dobs)** is mean absolute RGB difference between a future generated image and the observed starting image, averaged over both action branches. **Paired disagreement** is mean absolute difference between those branches. RGB values run from 0 to 1. Lower is better for these specific stability measurements. Each camera is normalized by its selected pixels, then the two external cameras receive equal weight. Future slots exclude frame zero. We average seeds within each input, then give inputs equal weight.

The strict comparison contains three inputs and two seeds, six matched units. These same saved outputs were previously scored on smaller masks.

'''+table('strict_matrix')+'''

Full pairing has **0.0381% more background error** and **2.5624% more disagreement** than anchoring on the two user-selected cameras. Quarter pairing differs by **+0.00694%** and **+0.1056%**, respectively. These small averages do not establish a pairing advantage.

Keeping the historical preferred camera fixed separates region changes from adding another camera: full pairing's relative penalty changes from **+6.2654% to +0.0711%** for background error and **+85.6839% to +4.6883%** for disagreement. Only the scored pixels changed here. Broader averages can dilute a localized change; this does not prove the older error disappeared.

Across all 15 inputs, the default-backend historical comparison is descriptive and separate from the strict comparison above. Its 75 primary pairs contain 25 input/seed units and three methods. Technical repeats and sensitivity runs are excluded from these means.

'''+table('historical_all_15_case_weighted')+'''

Full pairing differs from anchoring by **+0.0221% background error** and **−0.4070% disagreement**. Repeated windows and seeds are not independent physical scenes. The five provided initial layouts have no validated factual future; their scores compare with starting images, not a known correct action outcome.

'''+ '\n'.join(cases)+'''

The [45-row CSV](environment/user_background_20261130/historical_case_summary.csv) includes camera-specific scores and seed counts. The [full rescoring](../results/analysis/user_background_20261130/summary.json) retains all 177 completed short pairs, three long rollouts, separate chunks and technical records. Those extra records are not added to the primary 15-input means.

## Existing five-second example

The previous five-second generation remains one input/seed. Re-evaluated on your two camera masks:

'''+table('long_rollout')+'''

Full pairing has **0.1830% more background error** and **1.4118% less disagreement** than anchoring. This is a small tradeoff on one trajectory. The recorded replay includes orientation/gripper changes, and these regions are not independently certified as unchanged for the full horizon.

## Why measured error can look larger than visible motion

The generated first frame already differs from the observed starting image. **R0** measures that initial appearance difference; **Dobs** measures future difference from the observed image; **Dself** measures future change relative to the generated first frame.

'''+ '\n'.join(temporal)+'''

These are overlapping absolute-difference statistics, **not additive error components**. Subtracting R0 from Dobs does not yield corrected motion. Repeating the generated first frame gives Dself=0 while retaining initial appearance error, so Dself alone also cannot show useful action prediction. The [temporal diagnostic](../results/analysis/user_background_20261130/temporal_diagnostic/summary.json) includes that static control and all frame-level values.

<!-- NEW_GENERATION_START -->
## New generation with your masks

Pending terminal job 3289324 and independent verification. The frozen experiment uses three directly marked inputs, two seeds, anchoring/full/quarter pairing, and two technical controls: 18 scientific pairs plus two controls. Both external cameras enter guidance with equal camera weights. Model parameters, cached inputs, actions, noise, schedule, strict numerical backend and sampler remain fixed. Mask geometry and guided camera count both change relative to the earlier run; this is not an isolated causal test of mask quality.

The unguided bridge and active zero-pair control have passed during the run. Only the first input/seed receives the native bridge; the six old unguided outputs will be explicitly reused. New videos have five frames at 5 FPS: one second of display and 0.8 seconds between first and last sample. This does not add five-second predictions for all 15 inputs.
<!-- NEW_GENERATION_END -->

<!-- VALIDATION_START -->
## Verification and resources

Exact raster import, historical arithmetic and temporal diagnostics passed independent checks. All 277 CPU tests passed before launch. The first integration attempt failed because a test fixture omitted the new Slurm script; the fixture was repaired and all 165 integration tests passed. The 112 unit tests had already passed against the same production source. Failed attempts and metadata corrections remain in the dated evidence folder.

Job 3289324 reserves one A100 for at most 30 minutes within the existing 14-hour cumulative reservation cap. Final elapsed GPU time and estimated SU are pending. The final holdout remains unused.
<!-- VALIDATION_END -->

<!-- NEXT_STUDY_START -->
## Research direction

The evaluation makes background definition an explicit part of the result. The new comparison tests whether guiding these broader regions changes the earlier tradeoff. Later method selection also needs an independent robot-motion check: static videos or identical action branches can earn attractive background scores while failing the prediction task. Robot-action accuracy, calibrated physical motion and independent-site generalization remain unestablished.
<!-- NEXT_STUDY_END -->
'''
p=ROOT/'docs/user_background_study_20261130.md'
if p.exists():raise FileExistsError('Refusing to replace an existing report; edit it explicitly.')
p.write_text(report)
print('Working report:',p,'bytes',p.stat().st_size)
