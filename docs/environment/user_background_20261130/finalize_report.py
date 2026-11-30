"""Update the research narrative and live project pointers from completed evidence."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
S=json.loads((ROOT/'results/analysis/user_background_new_generation_20261130/summary.json').read_text())
A=json.loads((HERE/'independent_new_generation_verification.json').read_text())
C=json.loads((HERE/'job_accounting.json').read_text())
assert S['status']==A['status']=='passed' and S['run_sha256']==A['run_sha256'] and C['all_recorded_accounting_final']
rows=[r for r in S['aggregates'] if r['view_scope']=='both_external_equal' and r['generation'] in ['new','reused_M0']]
labels={'M0':'Unguided M0 (six historical outputs reused)','B_anchor':'New independent anchoring','M2_full':'New full pairing + anchoring','M2_quarter':'New quarter pairing + anchoring'}
rows.sort(key=lambda r:list(labels).index(r['method']))
table='\n'.join(['| Method | Background error (Dobs) | Paired disagreement |','|---|---:|---:|']+[f"| {labels[r['method']]} | {r['Dobs']:.9f} | {r['pair_gap']:.9f} |" for r in rows])
temporal='\n'.join(['| Method | Initial appearance error (R0) | Future change from generated first frame (Dself) |','|---|---:|---:|']+[f"| {labels[r['method']]} | {r['R0']:.9f} | {r['Dself']:.9f} |" for r in rows])
new='''## New generation with your masks: completed

Job **3289324** generated 18 scientific pairs: three directly marked inputs × two seeds × independent anchoring, full pairing and quarter pairing. Two additional technical controls are excluded from scientific means. Both external cameras enter guidance with equal camera weights. Model parameters, cached inputs, actions, noise, schedule, strict numerical backend and sampler remain fixed. Mask geometry and guided camera count both change relative to the older run, so this is not an isolated causal test of mask quality.

All six historical unguided M0 outputs are reused as the baseline. One newly generated M0 control exactly matches its historical counterpart; this is one bridge unit, not six fresh M0 replications. The active zero-pair control exactly matches anchoring, including its first gradients. All 114 correction records were active.

'''+table+'''

Compared with **new anchoring**, full pairing increases background error by **1.3954%** and disagreement by **5.5880%**. Quarter pairing increases them by **0.6630%** and **0.1921%**. Both pairing settings have higher background error in **all six matched units**. Neither improves both primary measurements in any unit. Full pairing reduces disagreement in two units and quarter pairing in four; the average disagreement is still higher in both cases.

Compared with **old anchoring evaluated on exactly the same user regions**, new anchoring reduces background error by **1.8004% in the mean**, with reductions in all six units, but increases disagreement by **3.6328%**. Against reused M0, its changes are **−1.8875% background error** and **+2.9778% disagreement**. This is a tradeoff, not improvement on every metric. New full and quarter pairing also lower background error relative to their respective old generations (−0.4680% and −1.1561%) while raising disagreement (+6.6900% and +3.7224%).

The temporal measurements explain why the conclusions depend on what is measured:

'''+temporal+'''

Full pairing has **0.2679% less change from its own generated first frame** than new anchoring, despite greater difference from the observed input. Quarter pairing differs by −0.0155% on this temporal measure. A method can make a video more internally static while preserving the wrong appearance. These measurements are separate; neither a subtraction of initial error nor low temporal change establishes correct action response.

The new clips contain five frames at 5 FPS: one second of display and 0.8 seconds between first and last sample. This experiment does not add five-second predictions for all 15 inputs. Open the [offline overview and video gallery](environment/user_background_20261130/report/index.html), [new aggregate table](../results/analysis/user_background_new_generation_20261130/aggregates.csv), or [per-unit results](../results/analysis/user_background_new_generation_20261130/per_unit.csv). The earlier five-second example remains separately rescored above.
'''
validation='''## Verification and resources

Exact raster import, historical arithmetic and temporal diagnostics passed independent checks. The new native-output audit checked all 20 pairs, 120 camera videos, unchanged model/source records, saved gradient evidence, and both exact controls; it passed 5,611 checks. Summary arithmetic is linked to those native metrics and the separately frozen historical scores. All 277 CPU tests passed before launch: 112 unit tests and 165 integration tests. The first integration attempt exposed a missing new Slurm file in a synthetic test fixture; the repaired fixture passed, with production source unchanged. Failed attempts and metadata corrections remain preserved.

The final scheduler state is **COMPLETED, exit 0:0**. This round allocated one A100 for **993 seconds (16.55 minutes)**, approximately **37.2375 SU** at the verified rate. This is an elapsed-time estimate, not posted billing. Cumulative recorded actual allocation is **15,618 GPU-seconds (4.338333 hours)**; conservative reservations total **14 of 14 hours** under the local cap. No project jobs remain active. The final holdout remains unused.

Evidence: [native audit](environment/user_background_20261130/independent_new_generation_verification.json), [new analysis](../results/analysis/user_background_new_generation_20261130/summary.json), [CPU validation](environment/user_background_20261130/cpu_validation_final.json), and [accounting](environment/user_background_20261130/job_accounting.json).
'''
next_text='''## What this changes in the study

Your regions improve the relevance of the question we measure, but the measured method comparison remains unfavorable to pairing. The strongest supported observation is that anchoring these broader areas in both cameras reduces departure from the input; adding pairing partly gives up that benefit and does not improve mean disagreement. The small reduction in within-video change under pairing is a different observation and should not be called better action-conditioned prediction.

For subsequent development, retain **new independent anchoring as the reference for background fidelity**, keep both camera scores and all three temporal/appearance measurements, and keep the masks fixed before generating further comparisons. A next useful test would separate the two changes made here: use the user masks in the original single guided camera, then add the second camera with all other settings fixed. That would identify whether region support or the extra view drives the measured anchoring benefit. It has not been run.

Before selecting a method for overall robot prediction, the study also needs an independent action-response measurement. A future five-second rerun should compare anchoring with unguided prediction using these fixed regions and a separately validated foreground-motion check. Simply tuning pairing to reduce disagreement could favor static or identical branches. Robot-action accuracy, calibrated physical motion and independent-site generalization remain unestablished. These are future experiments, not completed evidence or presentation plans.
'''
p=ROOT/'docs/user_background_study_20261130.md';text=p.read_text()
text=re.sub(r'\*\*Working status:\*\*.*?audit\.', '**Completed:** all 15 inputs were rescored, and a new controlled GPU study tested your regions during generation. New anchoring reduces background error relative to its previous version; adding full or quarter pairing still worsens that error in all six tested units.',text,count=1,flags=re.S)
for marker,body in [('NEW_GENERATION',new),('VALIDATION',validation),('NEXT_STUDY',next_text)]:
 pattern=f'<!-- {marker}_START -->.*?<!-- {marker}_END -->'
 text,count=re.subn(pattern,body.strip(),text,flags=re.S);assert count==1
text=text.replace('A separate new generation experiment tests the regions inside the guidance itself.','A separate completed generation experiment tests the regions inside the guidance itself.')
p.write_text(text)
status=ROOT/'STATUS.md';old=status.read_text();a=old.index('## November 30 user-selected background evaluation and new study');b=old.index('\n## ',a+3)
section='''## November 30 user-selected background study: completed

The user's regions are imported exactly: 18 direct drawings plus 12 same-camera copies across related episode windows, giving 30 masks for all 15 existing inputs. Masks cover 33.98–80.66%; all selected pixels and original UI status are retained. The user explicitly authorized all nonempty drawings. The [new research report](docs/user_background_study_20261130.md) is the current numerical update; earlier reports remain historical snapshots.

All 15 inputs have revised historical scores. On the unchanged strict six-unit outputs, full pairing differs from anchoring by +0.0381% background error and +2.5624% disagreement across both user-marked cameras. Holding the historical camera fixed, its error penalty falls from +6.2654% under the old small mask to +0.0711% under the user mask. This is an evaluation-region sensitivity result.

**New job 3289324 completed and independently passed**: 18 scientific pairs across three inputs/two seeds and two technical controls, using both external-camera user masks during generation. New anchoring mean error is 0.0278151163, full pairing 0.0282032418, and quarter pairing 0.0279995438. Full/quarter pairing add +1.3954%/+0.6630% background error and +5.5880%/+0.1921% disagreement versus new anchoring; both have higher error in all six units. New anchoring lowers error 1.8004% versus old anchoring under identical evaluation masks but raises disagreement 3.6328%. These are development tradeoffs; mask geometry and guided camera count changed together.

The new native audit verified all 20 pairs/120 MP4 and both exact controls. All 277 CPU tests passed. Initial appearance error and change relative to the generated first frame are reported separately; they are not additive error components. Action accuracy and independent physical-scene generalization remain unmeasured. Phase 2 remains active; holdout unused.

This allocation used 993 seconds, approximately37.2375SU (estimate, not posted billing). Cumulative actual allocation is15,618GPU-seconds/4.338333hours; conservative reservations are14/14hours. All project jobs are terminal. Source digest remains `e59d43c130cbda2e0695bb4b9f4a329279c0911439cd2e194cd9f72481203439`.

Read [all15input scores](docs/environment/user_background_20261130/historical_case_summary.csv), [new-generation summary](results/analysis/user_background_new_generation_20261130/summary.json), [offline figures/videos](docs/environment/user_background_20261130/report/index.html), and [final accounting](docs/environment/user_background_20261130/job_accounting.json). Next scientific questions are a same-camera mask ablation and independently measured foreground action response; neither is completed evidence.
'''
status.write_text(old[:a]+section+old[b:])
p=ROOT/'README.md';text=p.read_text();anchor='Phase 2 studies inference-time locality guidance for frozen Ctrl-World; the final\nholdout remains unused.\n';assert anchor in text
addition='''
The [November 30 user-background study](docs/user_background_study_20261130.md) is the latest numerical update. It uses your exact regions across all 15 inputs and adds a completed three-input/two-seed GPU experiment. New two-camera anchoring reduces background error relative to its old version, while full and quarter pairing still increase that error in every tested unit. Earlier small-mask percentages below remain historical. Read the [updated case table](docs/environment/user_background_20261130/historical_case_summary.csv) and [offline figures/video gallery](docs/environment/user_background_20261130/report/index.html). The new run and its controls passed independent verification; current CPU validation is277tests. No action-accuracy benefit is established.
'''
text=text.replace(anchor,anchor+addition,1).replace('the current November 30 suite passes 268.','the earlier November 30 suite passed 268; the user-background continuation passes 277.')
p.write_text(text)
p=ROOT/'docs/blockers.md';text=p.read_text().replace('Masks cover only small external-view regions and assume those\n   regions remain unaffected.','The historical masks covered small external-view regions; the November 30\n   user masks cover 33.98–80.66% of each external camera. Their being unaffected\n   across each full action/horizon still requires independent validation.')
text+='''\n\nNovember 30 user-region update: all15inputs now use exact user drawings for revised evaluation, with same-camera propagation across related windows. A new two-camera guided study completed18scientificpairs plus2controls. New anchoring lowers background error relative to its old generation, but raises disagreement; full/quarter pairing still have higher background error than new anchoring in all6units. All277CPUtests and the5,611-check native audit pass. Region choice is now explicit, but source-footage/output-informed selection is exploratory and propagation is not independent stability certification. New clips remain1second. This round used993seconds/~37.2375SU; cumulative actual allocation4.338333hours and conservative reservations14/14hours. Alljobs terminal. Read the [current study](user_background_study_20261130.md).\n'''
p.write_text(text)
p=ROOT/'docs/decisions.md';text=p.read_text();text+='''\n- 2026-11-30 completion: job3289324 passed independent native verification for20pairs/120MP4, including exact M0 and active-zero controls. The18scientificpairs show full/quarter pairing higher in Dobs than new anchoring across all6units. Final scheduler993seconds recorded once in the experiment ledger; estimated37.2375SU. Historical rescoring and new generation remain separately tabulated. Retain new anchoring as the background-fidelity reference, without claiming action accuracy or isolated mask-quality causality.\n''';p.write_text(text)
print('Final research narrative and live project pointers updated.')
