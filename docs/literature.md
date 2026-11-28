# Literature and source verification

## November 27 research update

Primary records and relevant method passages were checked on **2026-11-27
(America/Chicago)** for WorldOracle, GuidedWAM, AFFECT, the CoRL workshop paper
*Does Your World Model Know Actions Have Consequences?*, and ActRosetta. The
versioned sources, publication stages, access boundaries and implications are in
[the November 27 research note](research_update_20261127.md).

The next development study should diagnose the interaction of anchoring and
paired gradients, measure repeat variability, and validate action-response
evaluation. These are planned investigations, not demonstrated improvements.
Training-free sampling control is established related work; this project's
question remains the incremental value of pairing over independent guidance.
The completed development evidence is negative/mixed for that comparison; see
[current status](../STATUS.md) and [the frozen findings](../reports/milestone2/findings.md).

The registers below retain their historical wording and verification dates.
Their references to an untested hypothesis or planned implementation describe
the earlier audit, not the current experiment state. This update does not change
the frozen November 1 report or its bibliography and does not establish exhaustive
literature coverage or a priority claim.

## November 1 report recheck

All ten bibliography records were rechecked against primary publisher or arXiv
records for the CVPR-format report revision. Every work exists, and author names
match the primary records, including all 98 DROID authors. The report now uses the
official CVPR `ieeenat_fullname` bibliography style with complete author metadata.
IRASim and TITAN-Guide have verified ICCV page ranges; TITAN-Guide uses the
publisher's title spelling “Alignment.” WorldForge has its CVPR page range, and
WMReward is cited as its published CVPR 2026 paper rather than only as a preprint.
CoCo, Twin Rollouts, and OneWorld remain verified preprints.

The fresh source URLs, field checks, and access limits are recorded in
[`reference_recheck_a.json`](environment/reference_recheck_a.json) and
[`reference_recheck_b.json`](environment/reference_recheck_b.json). Some direct
CVF HTML requests returned HTTP 403; their indexed primary publisher records,
published PDFs, and corroborating author records were used as documented there.
The initial register below is historical; the locality hypothesis has since been
tested in the development study reported in `reports/milestone2/main.tex`.

## Original October 31 register

Checked on **2026-10-31 (America/Chicago)**. This register supplements the supplied `codex_audit.md`; it does not describe reproductions of any published experiment. Newly retrieved primary pages are identified below. The supplied audit's CVF page ranges are retained only as inherited metadata where this session did not retrieve the publisher page. The report uses primary preprint records for those entries to avoid overstating publisher verification.

| Key / work | Authors | Publication record | Primary source and evidence location | Relation to this project | Verification in this session |
|---|---|---|---|---|---|
| `irasim2025` — IRASim: A Fine-Grained World Model for Robot Manipulation | Fangqi Zhu; Hongtao Wu; Song Guo; Yuxiao Liu; Chilam Cheang; Tao Kong | ICCV 2025; pages 9834–9844 inherited from supplied audit | [Authors' project](https://gen-irasim.github.io/), title/authors/acceptance banner and method overview | Frame-level action conditioning motivates checking action/frame alignment | Project metadata and overview retrieved; implementation not reproduced |
| `ctrlworld2026` — Ctrl-World: A Controllable Generative World Model for Robot Manipulation | Yanjiang Guo; Lucy Xiaoyang Shi; Jianyu Chen; Chelsea Finn | ICLR 2026; arXiv:2510.10125 first posted 2025 | [Authors' project](https://ctrl-world.github.io/), header; [arXiv v3](https://arxiv.org/abs/2510.10125v3), title/authors/abstract | Frozen multi-view, action-conditioned backbone | Project conference label and arXiv metadata/abstract retrieved; local reproduction remains a separate gate |
| `coco2026` — Overcoming Statistical Bias in Action-Controllable World Models | Yuhong Shi; Zhenhao Chu; Jie Wei; Jun Hao; Jianyi Liu; Jingwen Fu | arXiv:2608.04653v1 (2026) | [Primary abstract](https://arxiv.org/abs/2608.04653v1); supplied audit records full method inspection | Statistical shortcuts motivate hold/opposite-action diagnostics; does not demonstrate a failure of our checkpoint | Identity and abstract retrieved; training-method distinction also supported by inherited audit |
| `titan2025` — TITAN-Guide: Taming Inference-Time AligNment for Guided Text-to-Video Diffusion Models | Christian Simon; Masato Ishii; Akio Hayakawa; Zhi Zhong; Shusuke Takahashi; Takashi Shibuya; Yuki Mitsufuji | ICCV 2025; arXiv:2508.00289v1 | [Primary abstract](https://arxiv.org/abs/2508.00289v1), abstract and acceptance comment | Forward-gradient latent guidance is related but distinct from our planned reverse-mode gradient | Identity, acceptance comment, and forward-gradient description retrieved; no memory claim transferred to this project |
| `worldforge2026` — Taming Video Models for 3D and 4D Generation via Zero-Shot Camera Control | Chenxi Song; Yanming Yang; Tong Zhao; Ruibo Li; Chi Zhang | CVPR 2026; arXiv:2509.15130 first posted 2025 | [Primary v3 abstract](https://arxiv.org/abs/2509.15130v3), method overview and acceptance comment | Inference-time intra-step motion refinement supports investigating sampling control | Metadata and overview retrieved; no reproduction |
| `wmreward2026` — Inference-time Physics Alignment of Video Generative Models with Latent World Models | Jianhao Yuan; Xiaofeng Zhang; Felix Friedrich; Nicolas Beltran-Velez; Melissa Hall; Reyhane Askari-Hemmat; Xiaochuang Han; Nicolas Ballas; Michal Drozdzal; Adriana Romero-Soriano | arXiv:2601.10553v2 (2026); CVPR 2026 attribution inherited from supplied audit | [Primary abstract](https://arxiv.org/abs/2601.10553v2); [paper](https://arxiv.org/html/2601.10553v2), §2.3 and §5 | Pretrained VJEPA-2 provides a reward without further training; avoiding a newly trained reward alone is not a novelty claim | Metadata, reward passages, and no-further-training conclusion retrieved |
| `twin2026` — Twin Rollouts: Noise-Coupled Counterfactual Branching in Interactive Video World Models | Yu Ma; Hongli Shi; Xinran Xu | arXiv:2608.08982v1 (2026) | [Primary abstract](https://arxiv.org/abs/2608.08982v1); [paper §3](https://arxiv.org/html/2608.08982v1#S3), minimal illustration | Shared noise and locality motivate paired diagnostics; simulator descendant masks differ from our conservative observed-image masks | Metadata and §3 retrieved: a small deterministic illustration exists, while a full video campaign is deferred |
| `oneworld2026` — OneWorld: Learning Consistent Physics Across Actions in World Models | Ke He; Yichen Ding; Bin Yang | arXiv:2609.30946v1 (2026) | [Primary abstract](https://arxiv.org/abs/2609.30946v1); [paper](https://arxiv.org/html/2609.30946v1), §3 and Appendix D.6/inference | Learned mechanism evidence couples branches; independent Gaussian branch noise differs from this study's shared-noise design | Identity, interpreter/world-model training, and independent-noise passages retrieved |
| `droid2024` — DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset | Alexander Khazatsky; Karl Pertsch; Suraj Nair; Ashwin Balakrishna; Sudeep Dasari; **Siddharth Karamcheti**; et al.; complete author list in `reports/milestone2/droid_official.bib` | Robotics: Science and Systems XX, 2024 | [Official RSS proceedings](https://www.roboticsproceedings.org/rss20/p120.html), author list and BibTeX block | Source of recorded robot observations/states and calibration conventions | Publisher metadata retrieved; official BibTeX downloaded rather than reconstructed. Sixth author is not S. Singh |
| `lpips2018` — The Unreasonable Effectiveness of Deep Features as a Perceptual Metric | Richard Zhang; Phillip Isola; Alexei A. Efros; Eli Shechtman; Oliver Wang | CVPR 2018; pages 586–595 inherited from supplied audit | [Primary preprint](https://arxiv.org/abs/1801.03924v2); [CVF record](https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_The_Unreasonable_Effectiveness_CVPR_2018_paper.html) | Perceptual metric for aligned factual replay only; not counterfactual video accuracy | arXiv identity/abstract retrieved; direct CVF request returned 403; runtime preprocessing unvalidated |

The full bibliography is `reports/milestone2/references.bib`. All ten records have explicit keys; the draft cites the small subset needed for its argument. Identity checks do not establish experimental correctness or priority. No claim that shared random noise establishes physical causality is made. The proposed contribution is the *incremental value of paired feedback over independent guidance* on frozen Ctrl-World predictions, which remains an untested hypothesis.
