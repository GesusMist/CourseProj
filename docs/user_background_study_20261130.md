# User-selected background study — November 30, 2026

Your regions now define evaluation for all 15 existing development inputs. The earlier large percentage penalties for pairing mostly shrink across these broader regions. This changes the interpretation of the old scores; the saved videos are unchanged. A separate completed generation experiment tests the regions inside the guidance itself.

**Completed:** all 15 inputs were rescored, and a new controlled GPU study tested your regions during generation. New anchoring reduces background error relative to its previous version; adding full or quarter pairing still worsens that error in all six tested units.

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

| Method | Background error (Dobs) | Paired disagreement |
|---|---:|---:|
| Unguided (M0) | 0.028350218 | 0.003612059 |
| Independent anchoring | 0.028325080 | 0.003589227 |
| Full pairing + anchoring | 0.028335863 | 0.003681200 |
| Quarter pairing + anchoring | 0.028327044 | 0.003593016 |

Full pairing has **0.0381% more background error** and **2.5624% more disagreement** than anchoring on the two user-selected cameras. Quarter pairing differs by **+0.00694%** and **+0.1056%**, respectively. These small averages do not establish a pairing advantage.

Keeping the historical preferred camera fixed separates region changes from adding another camera: full pairing's relative penalty changes from **+6.2654% to +0.0711%** for background error and **+85.6839% to +4.6883%** for disagreement. Only the scored pixels changed here. Broader averages can dilute a localized change; this does not prove the older error disappeared.

Across all 15 inputs, the default-backend historical comparison is descriptive and separate from the strict comparison above. Its 75 primary pairs contain 25 input/seed units and three methods. Technical repeats and sensitivity runs are excluded from these means.

| Method | Background error (Dobs) | Paired disagreement |
|---|---:|---:|
| Unguided (M0) | 0.023483632 | 0.005222117 |
| Independent anchoring | 0.023457763 | 0.005224245 |
| Full pairing + anchoring | 0.023462950 | 0.005202981 |

Full pairing differs from anchoring by **+0.0221% background error** and **−0.4070% disagreement**. Repeated windows and seeds are not independent physical scenes. The five provided initial layouts have no validated factual future; their scores compare with starting images, not a known correct action outcome.

| Input | Seeds | M0 error | Anchor error | Full-pair error | Anchor disagreement | Full-pair disagreement |
|---|---:|---:|---:|---:|---:|---:|
| `exploratory_0001_start0` | 1 | 0.0130578 | 0.0129681 | 0.0129816 | 0.0046393 | 0.0044352 |
| `exploratory_0007_start0` | 1 | 0.0115279 | 0.0115039 | 0.0114900 | 0.0033904 | 0.0034472 |
| `exploratory_0008_start0` | 1 | 0.0129195 | 0.0129140 | 0.0129123 | 0.0029231 | 0.0028523 |
| `exploratory_0010_start0` | 1 | 0.0124051 | 0.0123675 | 0.0123947 | 0.0050928 | 0.0050231 |
| `exploratory_0012_start0` | 1 | 0.0111943 | 0.0111979 | 0.0111921 | 0.0031888 | 0.0032549 |
| `official_1799_start14` | 2 | 0.0134970 | 0.0134841 | 0.0134729 | 0.0048004 | 0.0047080 |
| `official_1799_start23` | 2 | 0.0127163 | 0.0126827 | 0.0127144 | 0.0024270 | 0.0025221 |
| `official_1799_start6` | 2 | 0.0134566 | 0.0134406 | 0.0134528 | 0.0047040 | 0.0047211 |
| `official_18599_start1` | 2 | 0.0425525 | 0.0425672 | 0.0425480 | 0.0069408 | 0.0070295 |
| `official_18599_start10` | 2 | 0.0423600 | 0.0423256 | 0.0423136 | 0.0098218 | 0.0098245 |
| `official_18599_start14` | 2 | 0.0419805 | 0.0419238 | 0.0419215 | 0.0050153 | 0.0049885 |
| `official_199_start6` | 2 | 0.0315352 | 0.0315144 | 0.0315093 | 0.0064027 | 0.0062546 |
| `official_899_start113` | 2 | 0.0322511 | 0.0322260 | 0.0322497 | 0.0090671 | 0.0090412 |
| `official_899_start18` | 2 | 0.0304468 | 0.0304055 | 0.0304373 | 0.0065263 | 0.0064935 |
| `official_899_start8` | 2 | 0.0303539 | 0.0303451 | 0.0303541 | 0.0034238 | 0.0034490 |

The [45-row CSV](environment/user_background_20261130/historical_case_summary.csv) includes camera-specific scores and seed counts. The [full rescoring](../results/analysis/user_background_20261130/summary.json) retains all 177 completed short pairs, three long rollouts, separate chunks and technical records. Those extra records are not added to the primary 15-input means.

## Existing five-second example

The previous five-second generation remains one input/seed. Re-evaluated on your two camera masks:

| Method | Background error (Dobs) | Paired disagreement |
|---|---:|---:|
| Unguided (M0) | 0.031630353 | 0.008423777 |
| Independent anchoring | 0.031459142 | 0.008377672 |
| Full pairing + anchoring | 0.031516704 | 0.008259397 |

Full pairing has **0.1830% more background error** and **1.4118% less disagreement** than anchoring. This is a small tradeoff on one trajectory. The recorded replay includes orientation/gripper changes, and these regions are not independently certified as unchanged for the full horizon.

## Why measured error can look larger than visible motion

The generated first frame already differs from the observed starting image. **R0** measures that initial appearance difference; **Dobs** measures future difference from the observed image; **Dself** measures future change relative to the generated first frame.

| Historical strict method | Initial appearance error (R0) | Error from observed image (Dobs) | Change from generated first frame (Dself) |
|---|---:|---:|---:|
| M2_pair_quarter | 0.02754678 | 0.02832704 | 0.00618323 |
| B_anchor | 0.02753912 | 0.02832508 | 0.00619329 |
| M0 | 0.02755710 | 0.02835022 | 0.00619788 |
| M2_full | 0.02754103 | 0.02833586 | 0.00620211 |

These are overlapping absolute-difference statistics, **not additive error components**. Subtracting R0 from Dobs does not yield corrected motion. Repeating the generated first frame gives Dself=0 while retaining initial appearance error, so Dself alone also cannot show useful action prediction. The [temporal diagnostic](../results/analysis/user_background_20261130/temporal_diagnostic/summary.json) includes that static control and all frame-level values.

## New generation with your masks: completed

Job **3289324** generated 18 scientific pairs: three directly marked inputs × two seeds × independent anchoring, full pairing and quarter pairing. Two additional technical controls are excluded from scientific means. Both external cameras enter guidance with equal camera weights. Model parameters, cached inputs, actions, noise, schedule, strict numerical backend and sampler remain fixed. Mask geometry and guided camera count both change relative to the older run, so this is not an isolated causal test of mask quality.

All six historical unguided M0 outputs are reused as the baseline. One newly generated M0 control exactly matches its historical counterpart; this is one bridge unit, not six fresh M0 replications. The active zero-pair control exactly matches anchoring, including its first gradients. All 114 correction records were active.

| Method | Background error (Dobs) | Paired disagreement |
|---|---:|---:|
| Unguided M0 (six historical outputs reused) | 0.028350218 | 0.003612059 |
| New independent anchoring | 0.027815116 | 0.003719618 |
| New full pairing + anchoring | 0.028203242 | 0.003927470 |
| New quarter pairing + anchoring | 0.027999544 | 0.003726764 |

Compared with **new anchoring**, full pairing increases background error by **1.3954%** and disagreement by **5.5880%**. Quarter pairing increases them by **0.6630%** and **0.1921%**. Both pairing settings have higher background error in **all six matched units**. Neither improves both primary measurements in any unit. Full pairing reduces disagreement in two units and quarter pairing in four; the average disagreement is still higher in both cases.

Compared with **old anchoring evaluated on exactly the same user regions**, new anchoring reduces background error by **1.8004% in the mean**, with reductions in all six units, but increases disagreement by **3.6328%**. Against reused M0, its changes are **−1.8875% background error** and **+2.9778% disagreement**. This is a tradeoff, not improvement on every metric. New full and quarter pairing also lower background error relative to their respective old generations (−0.4680% and −1.1561%) while raising disagreement (+6.6900% and +3.7224%).

The temporal measurements explain why the conclusions depend on what is measured:

| Method | Initial appearance error (R0) | Future change from generated first frame (Dself) |
|---|---:|---:|
| Unguided M0 (six historical outputs reused) | 0.027557096 | 0.006197878 |
| New independent anchoring | 0.027068852 | 0.006167089 |
| New full pairing + anchoring | 0.027444662 | 0.006150567 |
| New quarter pairing + anchoring | 0.027241950 | 0.006166131 |

Full pairing has **0.2679% less change from its own generated first frame** than new anchoring, despite greater difference from the observed input. Quarter pairing differs by −0.0155% on this temporal measure. A method can make a video more internally static while preserving the wrong appearance. These measurements are separate; neither a subtraction of initial error nor low temporal change establishes correct action response.

The new clips contain five frames at 5 FPS: one second of display and 0.8 seconds between first and last sample. This experiment does not add five-second predictions for all 15 inputs. Open the [offline overview and video gallery](environment/user_background_20261130/report/index.html), [new aggregate table](../results/analysis/user_background_new_generation_20261130/aggregates.csv), or [per-unit results](../results/analysis/user_background_new_generation_20261130/per_unit.csv). The earlier five-second example remains separately rescored above.

## Verification and resources

Exact raster import, historical arithmetic and temporal diagnostics passed independent checks. The new native-output audit checked all 20 pairs, 120 camera videos, unchanged model/source records, saved gradient evidence, and both exact controls; it passed 5,611 checks. Summary arithmetic is linked to those native metrics and the separately frozen historical scores. All 277 CPU tests passed before launch: 112 unit tests and 165 integration tests. The first integration attempt exposed a missing new Slurm file in a synthetic test fixture; the repaired fixture passed, with production source unchanged. Failed attempts and metadata corrections remain preserved.

The final scheduler state is **COMPLETED, exit 0:0**. This round allocated one A100 for **993 seconds (16.55 minutes)**, approximately **37.2375 SU** at the verified rate. This is an elapsed-time estimate, not posted billing. Cumulative recorded actual allocation is **15,618 GPU-seconds (4.338333 hours)**; conservative reservations total **14 of 14 hours** under the local cap. No project jobs remain active. The final holdout remains unused.

Evidence: [native audit](environment/user_background_20261130/independent_new_generation_verification.json), [new analysis](../results/analysis/user_background_new_generation_20261130/summary.json), [CPU validation](environment/user_background_20261130/cpu_validation_final.json), and [accounting](environment/user_background_20261130/job_accounting.json).

## What this changes in the study

Your regions improve the relevance of the question we measure, but the measured method comparison remains unfavorable to pairing. The strongest supported observation is that anchoring these broader areas in both cameras reduces departure from the input; adding pairing partly gives up that benefit and does not improve mean disagreement. The small reduction in within-video change under pairing is a different observation and should not be called better action-conditioned prediction.

For subsequent development, retain **new independent anchoring as the reference for background fidelity**, keep both camera scores and all three temporal/appearance measurements, and keep the masks fixed before generating further comparisons. A next useful test would separate the two changes made here: use the user masks in the original single guided camera, then add the second camera with all other settings fixed. That would identify whether region support or the extra view drives the measured anchoring benefit. It has not been run.

Before selecting a method for overall robot prediction, the study also needs an independent action-response measurement. A future five-second rerun should compare anchoring with unguided prediction using these fixed regions and a separately validated foreground-motion check. Simply tuning pairing to reduce disagreement could favor static or identical branches. Robot-action accuracy, calibrated physical motion and independent-site generalization remain unestablished. These are future experiments, not completed evidence or presentation plans.
