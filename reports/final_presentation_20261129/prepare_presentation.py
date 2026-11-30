#!/usr/bin/env python3
"""Prepare a new presentation draft from verified saved evidence; no model calls.
Writes only reports/final_presentation_20261129. Existing slide edits are protected.
"""
from pathlib import Path
import argparse,csv,hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
D=ROOT/'docs/environment/further_study_20261128';E=HERE/'evidence';F=HERE/'figures'
BG='F8F7F3';INK='172B3A';MUTED='526575';TEAL='007F82';ORANGE='CE7923';PURPLE='6952A3';PALE='E7EFED';LINE='CED8D9'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def text(x,y,w,h,value,size=22,color=INK,bold=False,align='left'):
 return dict(type='text',x=x,y=y,w=w,h=h,text=value,size=size,color=color,bold=bold,align=align)
def rect(x,y,w,h,fill=PALE,stroke=None,round=True):return dict(type='rect',x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,round=round)
def image(x,y,w,h,path,alt):return dict(type='image',x=x,y=y,w=w,h=h,path=path,alt=alt)
def base(title,eyebrow,source,backup=False):
 return {'title':title,'backup':backup,'sources':[source],'notes':'','objects':[text(.55,.3,11.8,.28,eyebrow.upper(),11,TEAL,True),text(.55,.87,12.25,.72,title,29,INK,True),rect(.55,6.92,12.2,.012,LINE,round=False),text(.55,7.05,11.9,.22,source,9,MUTED)]}
def add(s,*objs):s['objects'].extend(objs);return s
def card(s,x,y,w,h,heading,body,color=TEAL):add(s,rect(x,y,w,h),text(x+.24,y+.22,w-.48,.5,heading,23,color,True),text(x+.24,y+.94,w-.48,h-1.08,body,19))
def plot_contrast(rows,metric,out):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'pdf.fonttype':42,'svg.fonttype':'none'})
 cases=[('official_899_start8',0),('official_899_start8',1),('official_1799_start23',0),('official_1799_start23',1),('official_18599_start14',0),('official_18599_start14',1)]
 vals={a:[] for a in (.25,1.)}
 for a in vals:
  for c,s in cases:vals[a].append(float(next(r for r in rows if r['kind']=='case_seed' and r['metric']==metric and float(r['pair_weight'])==a and r['case_id']==c and int(r['seed'])==s)['m2_minus_anchor'])*1000)
 fig,ax=plt.subplots(figsize=(8.15,4.8),facecolor='#'+BG);ax.set_facecolor('#'+BG)
 y=np.arange(6)
 for a,col,offset,mark in [(.25,ORANGE,-.13,'o'),(1.,PURPLE,.13,'s')]:
  ax.scatter(vals[a],y+offset,c='#'+col,s=60,marker=mark,label=f'Pair weight {a:g}',zorder=5)
  for x,yy in zip(vals[a],y+offset):ax.plot([0,x],[yy,yy],c='#'+col,alpha=.33,lw=2)
  ax.scatter([np.mean(vals[a])],[6.7+offset],c='#'+col,marker='D',s=90,zorder=5)
 ax.axvline(0,c='#'+TEAL,lw=1.5);ax.axhline(6.15,c='#'+LINE,lw=1)
 ax.set_yticks(list(y)+[6.7],[f'{c.split("_")[1]} · seed {s}' for c,s in cases]+['Mean (6 units)']);ax.invert_yaxis()
 ax.set_xlabel('Paired minus anchoring (×10⁻³ RGB MAE)',labelpad=12)
 ax.grid(axis='x',color='#'+LINE,alpha=.65);ax.set_axisbelow(True)
 ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#'+LINE);ax.tick_params(axis='y',length=0)
 lo=min(-.08,min(vals[.25])*1.35);hi=max(vals[1.])*1.10;ax.set_xlim(lo,hi)
 ax.legend(loc='upper center',bbox_to_anchor=(.50,1.14),ncol=2,frameon=False)
 fig.subplots_adjust(left=.19,right=.98,top=.88,bottom=.16)
 for ext in ['png','pdf','svg']:fig.savefig(F/(out+'.'+ext),dpi=180)
 plt.close(fig)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--replace-draft',action='store_true');a=ap.parse_args()
 if (HERE/'slides.json').exists() and not a.replace_draft:raise FileExistsError('slides.json exists; preserve author edits or explicitly use --replace-draft')
 E.mkdir(exist_ok=True);F.mkdir(exist_ok=True);inputs={}
 paths=['docs/further_study_findings_20261128.md','docs/further_study_protocol_20261128.md','docs/environment/further_study_20261128/strict_weight_quarter_verification.json','docs/environment/further_study_20261128/results_summary.json','docs/environment/further_study_20261128/figures/strict_pair_weight_study_plotted.csv','docs/environment/further_study_20261128/strict_process_repeat_verification.json','docs/environment/further_study_20261128/precision_independent_verification.json','docs/environment/further_study_20261128/job_accounting.json','docs/environment/further_study_20261128/matrix_cpu_validation/validation.json','docs/environment/presentation_study_20261129/research_refresh.md','docs/environment/presentation_study_20261129/research_refresh_provenance.json','STATUS.md','docs/blockers.md']
 for rel in paths:
  p=ROOT/rel
  if not p.exists():continue
  inputs[rel]=sha(p)
  target=E/(p.name if p.name!='validation.json' else 'matrix_cpu_validation.json')
  shutil.copyfile(p,target)
 audit=json.loads((E/'strict_weight_quarter_verification.json').read_text());assert audit['status']=='passed' and not audit['holdout_consumed'] and len(audit['metric_rows'])==30
 summary=json.loads((E/'results_summary.json').read_text());assert summary['audit_sha256']==sha(E/'strict_weight_quarter_verification.json')
 rows=list(csv.DictReader((E/'strict_pair_weight_study_plotted.csv').open()))
 for r in rows:assert r['audit_sha256']==sha(E/'strict_weight_quarter_verification.json')
 plot_contrast(rows,'background_drift_mean','drift_by_unit');plot_contrast(rows,'pair_background_difference','pair_gap_by_unit')
 groups=summary['groups'];g=lambda role,method:next(x for x in groups if x['campaign_role']==role and x['method']==method)['means']
 anchor=g('weight_baseline','B_anchor');quarter=g('weight_quarter','M2');full=g('weight_baseline','M2');native=g('weight_baseline','M0')
 driftq=(quarter['background_drift_mean']/anchor['background_drift_mean']-1)*100;driftf=(full['background_drift_mean']/anchor['background_drift_mean']-1)*100
 gapq=(quarter['pair_background_difference']/anchor['pair_background_difference']-1)*100;gapf=(full['pair_background_difference']/anchor['pair_background_difference']-1)*100
 # This illustrative case is the original sentinel chosen before this weight study.
 # Native arrays remain untouched; only display copies and a mask overlay are made.
 run='strict_pilot_e345fbd3e50a20b3d9c4';case='official_899_start8_seed0';view=1
 for name,runname,method in [('M0',run,'M0'),('anchor',run,'B_anchor'),('quarter','strict_pilot_d50b0002ee26201b1656','M2'),('full',run,'M2')]:
  p=ROOT/'results/milestone2'/runname/(case+'_'+method)/'arrays.npz';inputs[p.relative_to(ROOT).as_posix()]=sha(p)
  pair=json.loads(p.with_name('pair.json').read_text());assert pair['arrays_sha256']==sha(p)
  with np.load(p) as arrays:
   def frame(x):return np.clip(np.rint(np.transpose(x,(1,2,0))*255),0,255).astype('uint8')
   for branch in ['a','b']:Image.fromarray(frame(arrays['generated_'+branch][view,4])).save(F/(name+'_'+branch+'.png'))
   if name=='anchor':
    initial=frame(arrays['initial'][view]);mask=arrays['mask'];display=initial.copy();display[mask]=(display[mask]*.35+np.array([0,200,190])*.65).astype('uint8')
    Image.fromarray(initial).save(F/'initial.png');Image.fromarray(display).save(F/'initial_mask.png');Image.fromarray(frame(arrays['factual_reference'][view,4])).save(F/'factual_endpoint.png');coverage=float(mask.mean())
 src='Nov 28 strict matrix · independent audit: strict_weight_quarter_verification.json'
 slides=[]
 s=base('Training-Free Causal Guidance','CSCE 689 · Final presentation draft · November 29, 2026','Shi Gu · Texas A&M University · Author review pending')
 add(s,text(.55,1.68,12.0,1.15,'for Action-Conditioned\nVideo Diffusion Models',31,INK,True),text(.58,3.07,11.8,.54,'Do paired futures help more than preserving each background?',23,MUTED),rect(.55,4.12,12.2,1.68,INK),text(.85,4.43,11.6,.95,'On this development study,\nindependent anchoring remains the stronger stability baseline.',25,'FFFFFF',True),text(.58,6.15,11.9,.4,'Frozen model  •  Matched comparisons  •  Reproducible negative result',18,TEAL,True))
 s['notes']='[45 sec] The submitted title is unchanged. Here causal means comparing action interventions inside a frozen video model, not proving real-world physical causality. The question is whether a proposed paired feedback term improves over a simpler independent preservation baseline. The short answer is no on the background outcomes tested. This is an AI-assisted author-review draft; the actual course AI policy and talk duration are not available. No submission is made.';slides.append(s)
 s=base('Same observation. Two action-conditioned futures.','Setup','Ctrl-World: Guo et al., arXiv:2510.10125v3 · DROID examples · native run/cached inputs')
 add(s,image(.6,2.0,3.5,2.1,'figures/initial.png','Observed initial external view, official899 start8'),text(.6,4.25,3.5,.66,'Observed frame + history\nOne cached noise realization',18,MUTED),rect(4.7,2.08,3.65,2.05,INK),text(4.95,2.45,3.15,1.2,'Frozen Ctrl-World\n50 denoising steps\nNo weight updates',23,'FFFFFF',True),text(8.65,2.0,.6,.5,'→',30,TEAL,True),text(8.65,3.58,.6,.5,'→',30,TEAL,True),rect(9.35,1.92,3.35,1.05),text(9.55,2.15,2.9,.6,'Replay poses\nFactual reference exists',16,INK,True),rect(9.35,3.47,3.35,1.05),text(9.55,3.7,2.9,.6,'Hold initial pose\nNo counterfactual truth',16,INK,True),text(.6,5.47,12.0,1.0,'Three camera views; five native slots.\nEvaluate future slots 1–4 on one fixed external-camera mask.',24,INK))
 s['notes']='[60 sec] Ctrl-World is the existing action-conditioned multiview model; the project adds sampling-time feedback. We compare recorded pose conditioning with holding the current absolute pose. A hold input is not an all-zero vector. The same realized history encoding and initial random noise are cached across methods and branches. Slot zero corresponds to the current instant and is excluded from future metrics. The replay has an observed future; hold does not. This figure is the original899 sentinel input, not a chosen success.';slides.append(s)
 s=base('The baseline is the central scientific control','Methods and metrics',src)
 card(s,.55,1.92,3.95,2.2,'M0 · no guidance','Native denoising\nCommon audited decoder')
 card(s,4.7,1.92,3.95,2.2,'B_anchor · independent','Keep each background\nclose to its initial image')
 card(s,8.85,1.92,3.95,2.2,'M2 · paired locality','Anchor both backgrounds\n+ encourage their agreement',PURPLE)
 add(s,text(.6,4.53,12.0,.6,'Paired objective = anchoring loss + λ × pair disagreement',23,INK,True),text(.6,5.32,5.92,1.15,'PRIMARY: background drift\nDistance from the initial image.\nLower is better.',21,TEAL,True),text(6.8,5.32,5.95,1.15,'SECONDARY: pair disagreement\nDistance between the two futures.\nAgreement alone is insufficient.',20,MUTED))
 s['notes']='[70 sec] This is the locality-only path: the action guidance term is disabled because calibration and tracking are unvalidated. B_anchor corrects each video without coupling it to the other. M2 adds the pair term with weight0,0.25,or1. Both losses use the same fixed initial mask. We update current latents at steps30,40,45, recompute model predictions at the same step, and advance the scheduler once. Every method uses sequence-safe decoding; a decoder repair is not counted as a guidance benefit. Drift and disagreement are normalized mean absolute RGB distances. Neither is robot action accuracy.';slides.append(s)
 s=base('Six comparison units; strong technical controls','Study design and reliability',src)
 add(s,text(.62,1.95,5.8,.7,'3 windows × 2 seeds = 6 units',27,INK,True),text(.62,2.87,5.65,1.35,'30 paired rollouts in the weight matrix\n18 baseline + 6 zero-pair + 6 quarter-weight\n60 branches · 180 camera videos',20),rect(6.55,1.95,6.2,3.7),text(6.85,2.22,5.58,.6,'Verified before interpreting rankings',22,TEAL,True),text(6.85,3.10,5.5,2.25,'Fresh-process repeat: 39 arrays exact\n(one window/seed, same hardware).\n\nPair weight zero: all 90 arrays match\nanchoring across all six units.',20),text(.62,5.92,12.0,.7,'Development only. Seeds, frames and repeated runs are not independent scenes.',20,MUTED,True))
 s['notes']='[60 sec] The historical study already covered15 inputs across seven campaigns, but these latest controls reuse three original windows. The weight matrix has30 paired executions; the statistical comparison unit is a window/seed, giving six matched units. Physical setup independence is not established. Strict backend controls make one full rollout exactly repeatable across processes on the tested A100 node. Turning pairing off exactly recovers independent anchoring across all six units. This supports the comparison technically; it is not a general numerical accuracy or cross-device proof.';slides.append(s)
 s=base('Weaker pairing helps, but anchoring still wins on drift','Primary result',src)
 add(s,image(.3,1.7,8.25,4.86,'figures/drift_by_unit.png','Every case seed drift contrast for quarter and full pairing versus anchoring'),text(8.88,2.14,3.9,.6,f'+{driftq:.2f}%',40,ORANGE,True),text(8.90,2.95,3.85,1.0,'mean drift vs anchoring\nat pair weight 0.25',21),text(8.88,4.22,3.9,.6,f'+{driftf:.2f}%',36,PURPLE,True),text(8.90,4.95,3.85,1.0,'at pair weight 1\nAll six units are worse.',20),text(.62,6.57,12.0,.25,'Positive = worse. Descriptive means; no confidence interval or held-out generalization claim.',12,MUTED))
 s['notes']='[75 sec] Each point is one matched case/seed, not a video frame. The vertical line is the independent anchoring result. Full pairing increases drift in all six units. Reducing pair weight to0.25 improves over full pairing in every unit but is still0.96percent worse on average than anchoring. Quarter pairing loses on drift in five of six units; the exception is1799 seed0. These percentages are ratios of aggregate means, not averages of per-unit percentages. The absolute means are0.00783959 anchoring and0.00791474 quarter pairing. All six quarter-weight outputs still have less drift than M0.';slides.append(s)
 s=base('Agreement between futures is a separate outcome','Secondary result',src)
 add(s,image(.3,1.7,8.25,4.86,'figures/pair_gap_by_unit.png','Every case seed pair disagreement contrast for quarter and full pairing versus anchoring'),text(8.88,2.14,3.9,.6,f'+{gapq:.2f}%',40,ORANGE,True),text(8.90,2.96,3.85,1.2,'mean pair disagreement\nvs anchoring at weight 0.25',20),text(8.88,4.44,3.9,.6,'0 / 6',36,TEAL,True),text(8.90,5.15,3.85,1.0,'units improve both metrics\nover anchoring.',20),text(.62,6.57,12.0,.25,'M0 has lower mean pair disagreement than anchoring, while its background drift is higher.',12,MUTED))
 s['notes']='[65 sec] Pair disagreement also improves when reducing the pairing weight, but remains29.54percent worse than anchoring on average. Full pairing is85.68percent worse. Quarter pairing improves disagreement for899 seed0, a different unit from its drift improvement. No unit improves both outcomes. The unguided model has the lowest mean disagreement but higher drift than anchoring, demonstrating that two predictions agreeing is not the same as either matching the original scene. The pair loss is an intermediate objective, so it need not decrease the finished-video pair metric.';slides.append(s)
 s=base('A lower local objective need not mean a better background','Numerical lesson','One fixed899/seed0/step30 · first_correction_bridge.json + precision_independent_verification.json')
 add(s,text(.62,1.98,12.0,.6,'M2 at the first correction: both branches updated',25,INK,True))
 card(s,.6,2.95,3.95,2.25,'Joint objective','↓ 1.56%\nThe combined loss falls.',TEAL)
 card(s,4.75,2.95,3.95,2.25,'Pair disagreement','↓ 13.83%\nThe predictions agree more.',TEAL)
 card(s,8.90,2.95,3.85,2.25,'Anchoring loss','↑ 0.54%\nThe background gets worse.',ORANGE)
 add(s,text(.62,5.79,12.0,.85,'Exact repetition is not exact arithmetic.\nRank methods on completed outputs, not one favorable loss trace.',23,INK,True))
 s['notes']='[65 sec] The controlled diagnostic restores the original latent at one step. Combined versus separate derivatives remain different despite exact repeated execution. Independent clone probes and the saved first-correction gradients link to the actual sampler. When both branches receive the paired correction, the joint objective falls1.5560percent but anchoring loss increases0.5438percent. This is a local tradeoff, not a claim about every step or every final output. Three of four separate clone probes also increased anchoring loss; unfavorable outcomes are retained. We did not measure a higher-precision gradient ground truth or isolate a single faulty kernel.';slides.append(s)
 s=base('Does the conclusion depend on a small background mask?','Replaceable slide · awaiting independent audit','Nov 29 fixed-mask robustness analysis · final result must be audited before inclusion')
 add(s,image(.62,2.05,4.9,2.94,'figures/initial_mask.png','Illustrative fixed initial background mask shown in cyan'),text(.62,5.22,5.1,.8,'Illustrative899 external view1\nMask overlay only; original mask stays fixed.',17,MUTED),text(6.05,2.05,6.6,1.35,'Prespecified evaluation-only checks:\noriginal mask, inner cores, boundary band.',23,INK,True),text(6.05,3.95,6.4,1.65,'Replace this panel with the audited\nNov 29 sensitivity result.\nNo result is assumed in this draft.',22,ORANGE,True))
 s['notes']='[55 sec; replace after review] This slide is reserved for the root-led offline fixed-mask robustness study. It uses saved outputs only and must not change guidance masks. Until the independent audit is provided, state the question and prespecified checks, not a result. The original mask overlay is illustrative and does not establish full-scene stability.';slides.append(s)
 s=base('Keep anchoring. Measure motion before stronger claims.','Conclusion and next step',src)
 add(s,text(.62,1.97,12.0,1.0,'The tested paired term does not add value\nover independent anchoring on mean background scores.',27,INK,True))
 card(s,.6,3.38,5.9,2.4,'What this study establishes','A reproducible sampling-time implementation.\nAn audited negative comparison.\nClear technical and measurement controls.')
 card(s,6.75,3.38,6.0,2.4,'What remains unmeasured','Calibrated action accuracy.\nIndependent physical-scene generalization.\nA validated stability–motion tradeoff.',ORANGE)
 add(s,text(.62,6.18,12.0,.5,'Next: validate motion measurement, then freeze a new evaluation protocol.',21,TEAL,True))
 s['notes']='[55 sec] The contribution is an honest controlled study rather than a claim that the proposed method must win. A weak pairing term reduces the disadvantage but has not beaten anchoring on mean outcomes. The next bottleneck is independent robot-motion measurement: a model could stabilize the background by suppressing motion. We cannot claim that happened, or that it did not, from current metrics. Keep M1/M3 disabled until their action measurement requirements are met. The final holdout stays unused. The measurement pilot and any newer robustness result belong to a separately dated exploratory analysis, not a retroactive change to historical masks or results.';slides.append(s)
 # Backup: reproducible illustrative output selection.
 s=base('One fixed example: visible outputs are supporting evidence','Backup A · original sentinel, not selected for a win','899/start8 · seed0 · external view1 · final future slot4 · matched caches · display copies only',True)
 for col,(key,label) in enumerate([('M0','M0'),('anchor','Anchoring'),('quarter','Pair λ = 0.25'),('full','Pair λ = 1')]):
  x=.62+col*3.12;add(s,text(x,1.9,2.96,.4,label,18,INK,True,align='center'),image(x,2.48,2.96,1.776,'figures/'+key+'_a.png','Replay endpoint '+label),image(x,4.58,2.96,1.776,'figures/'+key+'_b.png','Hold endpoint '+label))
 add(s,text(.62,2.25,11.95,.25,'REPLAY',11,TEAL,True),text(.62,4.35,11.95,.25,'HOLD',11,TEAL,True),text(.62,6.57,12,.23,'One illustrative unit. No visibility, human quality, or action-correctness conclusion is assigned.',11,MUTED))
 s['notes']='Backup only. The case is the original numerical-control sentinel fixed before the weight-study outcome. The same input/noise and one external camera are used for all methods. Rows show replay and hold, with columns unguided, anchoring, quarter pairing, and full pairing. These final-slot stills are display copies of saved float arrays, not the quantitative metric inputs. Differences are often subtle. Avoid assigning action correctness by eye; generated-output human validation has not been completed.';slides.append(s)
 s=base('Exact mean values and denominators','Backup B · all six matrix units',src,True)
 headers=['Method','Drift ↓','Pair disagreement ↓']
 for x,w,lab in zip([.7,7.0,9.8],[6.0,2.5,2.7],headers):add(s,text(x,2.05,w,.5,lab,21,TEAL,True))
 means=[('M0',native),('Independent anchoring',anchor),('M2, λ = 0 (active control)',g('weight_zero_pair','M2')),('M2, λ = 0.25',quarter),('M2, λ = 1',full)]
 for j,(label,vals) in enumerate(means):
  y=2.8+j*.6
  if j==1:add(s,rect(.55,y-.1,12.2,.56,PALE,round=False))
  add(s,text(.7,y,6,.42,label,20),text(7,y,2.5,.42,f"{vals['background_drift_mean']:.8f}",20),text(9.8,y,2.7,.42,f"{vals['pair_background_difference']:.8f}",20))
 add(s,text(.7,6.12,12.0,.6,'Mean across 6 window/seed units; equal seeds per window.\nMean absolute RGB distance on fixed masked pixels, future slots 1–4.',17,MUTED))
 s['notes']='The primary background drift averages the two branches relative to the observed initial image. Pair disagreement compares those branch predictions in the same mask. Equal seed counts make the case/seed mean equal to an equal-window average here. No physical-scene independence is established. The active-zero result is exactly equal to anchoring, including native arrays and scientific records; it is not merely rounding to the same displayed mean. Percent penalties use the anchor mean as denominator.';slides.append(s)
 s=base('Precision differences are repeatable, not explained away','Backup C · one restored state','precision_independent_verification.json · 31 native tensor files / 192 tensors / 2,322 checks',True)
 add(s,text(.62,1.98,12.0,.7,'Computed combined gradient versus sum of computed gradients',24,INK,True),text(.75,3.0,5.7,.7,'Replay branch: 7.85%',30,TEAL,True),text(7.0,3.0,5.7,.7,'Hold branch: 21.83%',30,ORANGE,True),text(.7,4.2,11.9,1.6,'Relative L2 difference; common separate-gradient-sum denominator.\nFP64 bookkeeping cannot turn BF16 derivatives into ground truth.\nComponent residuals partly cancel; their percentages are not causal shares.',21),text(.7,6.2,12,.4,'Frozen weights and matching forward values do not guarantee identical derivative arithmetic.',17,MUTED))
 s['notes']='F(C) is the native denoiser VJP of the combined clean gradient. F(A)+F(P) sums separately computed VJPs. The relative discrepancy is7.8537percent replay and21.8329percent hold. The diagnostic partitions incoming-gradient mismatch and response nonadditivity, but these vector residuals point partly against each other, so their norms cannot be added as causal percentages. Recomputing the final addition in FP64 does not remove already introduced native precision differences. No high-precision model ground truth was measured.';slides.append(s)
 s=base('Robot-motion measurement is still a feasibility question','Backup D · replaceable offline pilot','Motion review: annotations/motion_review_20261127 · new Nov 29 pilot remains separately versioned',True)
 card(s,.6,2.05,5.9,2.6,'Existing fixed-frame review','30 selected frames\n10 approximate visible landmarks\n20 ambiguous; no eligible direction score')
 card(s,6.75,2.05,6.0,2.6,'Rules for the next measurement','Keep ambiguous frames in the denominator.\nValidate localization uncertainty.\nScore only detectable, eligible motion.',ORANGE)
 add(s,text(.62,5.35,12.0,1.1,'Assistant labels are not human validation.\nAn unvalidated flow/tracker score is a diagnostic proxy, not action accuracy.',23,INK,True))
 s['notes']='The old30-frame package has assistant-derived labels only. None of its replay endpoint pairs passes the operational uncertainty requirement, so a direction score is unavailable. No detected displacement cannot be interpreted as proof of freezing. The new offline camera/visibility pilot may improve the evidence but does not automatically calibrate a tracker. Update this backup only with a reviewed artifact and preserve its distinct denominator and selection protocol. A factual future exists only for replay; it is not counterfactual truth for hold.';slides.append(s)
 s=base('Current literature strengthens the need for this comparison','Backup E · primary sources checked November 29','Primary-source links and transfer limits: evidence/research_refresh.md',True)
 items=[('GuidedWAM · Nov 2026','Frozen-model energy guidance in action space.\nDifferent derivative and control formulation.','arxiv.org/abs/2611.07912v1'),('AFFECT · Nov 2026','Matches action effects by training the world model.\nNot a drop-in inference-only method.','arxiv.org/abs/2611.25980v1'),('WorldOracle / RoboProbe · 2026','Ground evaluation in references or validated judgments.\nTrack exclusions and distinguish plausibility from action accuracy.','arxiv.org/abs/2610.18826v5  /  arxiv.org/abs/2611.32152v1')]
 for j,(title,body,url) in enumerate(items):
  y=1.9+j*1.5;add(s,text(.65,y,4.15,.6,title,20,TEAL,True),text(4.95,y,7.8,.82,body,19),text(4.95,y+.91,7.8,.3,url,11,MUTED))
 add(s,text(.65,6.46,12,.3,'Our contribution: audited controls and a negative result; no first-method or state-of-the-art claim.',16,INK,True))
 s['notes']='These are preprints; dates are submission or revision dates, not assumed conference acceptance. GuidedWAM uses analytic action-space energy guidance and omits the network Jacobian; its coefficients and speedup do not transfer. AFFECT trains the world model even though feature encoders are frozen. WorldOracle uses real-execution-grounded comparisons; RoboProbe validates targeted physical-plausibility judgments and reports abstention. These papers motivate careful evaluation rather than proving anything about our checkpoint. Backbone: Guo et al., Ctrl-World, https://arxiv.org/abs/2510.10125v3. Dataset: Khazatsky et al., DROID, https://www.roboticsproceedings.org/rss20/p120.html.';s['sources']+=['https://arxiv.org/abs/2611.07912v1','https://arxiv.org/abs/2611.25980v1','https://arxiv.org/abs/2610.18826v5','https://arxiv.org/abs/2611.32152v1'];slides.append(s)
 s=base('Evidence is reproducible; scope remains narrow','Backup F · audit and resource accounting','job_accounting.json · matrix_cpu_validation.json · historical STATUS snapshot',True)
 card(s,.6,2.05,5.9,2.7,'Latest November 28 round','7 completed allocations\n38 pairs including technical controls\n40.9 allocated GPU-minutes; ~92.03 SU')
 card(s,6.75,2.05,6.0,2.7,'Software and provenance','246 CPU tests pass\nAll 30 matrix pairs independently audited\nNative arrays, videos, hashes and sources saved')
 add(s,text(.65,5.35,12.0,1.1,'Historical study: 135 pairs across 15 development inputs.\nNew controls reuse inputs; neither count establishes independent physical scenes.',21,INK),text(.65,6.58,12,.22,'SU is an allocation-time estimate, not posted billing. Course author review and AI-policy check remain pending.',11,MUTED))
 s['notes']='The further-study round contains8 reliability-control pairs plus30 weight-matrix pairs, totaling38 paired rollouts and228 camera videos. The two earlier strict fixed-state diagnostics are separate and should not be confused with rollout counts. The full further-study round used2,454 allocated GPU seconds including loading and diagnostics, not inference-only latency. At135SU/hour the estimate is92.025SU. Latest CPU software validation covers81 unit and165 integration tests. The historical135-pair comparison contains15 development inputs,25 case/seed identities and49 campaign/case/seed units; these are not135 independent examples. This presentation is not a held-out final-study result.';slides.append(s)
 for n,s in enumerate(slides,1):add(s,text(12.4,7.05,.38,.22,str(n),9,MUTED,align='right'))
 save(HERE/'slides.json',{'title':'Training-Free Causal Guidance for Action-Conditioned Video Diffusion Models','author':'Shi Gu','date':'2026-11-29','status':'author_review_draft','main_slide_count':9,'assumed_duration_minutes':'8–10','replaceable_slides':[8,13],'slides':slides})
 outline=['# Final presentation evidence outline\n','Author-review draft, November29,2026. Assumed8–10 minutes;9 main slides plus6 backups. No coursework submission.\n','| Slide | Purpose | Evidence / boundary |\n|---|---|---|']
 for n,s in enumerate(slides,1):outline.append('| '+str(n)+(' (backup)' if s['backup'] else '')+' | '+s['title']+' | '+s['sources'][0]+' |')
 outline+=['\nMain conclusion: quarter-weight pairing remains worse than independent anchoring on mean background drift (+0.96%) and pair disagreement (+29.54%); six existing window/seed units, not independent physical scenes.','\nSlide8 is intentionally unresolved until the new mask sensitivity audit is supplied. Slide13 is the separately replaceable motion feasibility backup. No new result is assumed.','\nAI assistance: evidence extraction, checks, figures, slide drafting and speaker-note drafting. Shi Gu must review accuracy, claims and the applicable course policy before submission. No human annotations or instructor rules are fabricated.']
 (HERE/'presentation_outline.md').write_text('\n'.join(outline)+'\n')
 # Claim-level evidence ledger; statements with pending status cannot become results.
 claims=[('C01','1,5,6,9','Pairing0.25 worse than anchoring on mean drift0.96% and disagreement29.54%','strict_weight_quarter_verification.json','verified'),('C02','4,11','3windows×2seeds=6units;30pairs60branches180videos','strict_weight_quarter_verification.json','verified'),('C03','4','39savedarrays exact in one full-rollout repeat;90arrays exact in6-unit active-zero','strict_process_repeat_verification.json;strict_weight_quarter_verification.json','verified'),('C04','7','Both-branch step30 paired update joint−1.5560%,anchor+0.5438%,pair−13.8281%','docs/environment/further_study_20261128/first_correction_bridge.json','verified_prior_saved_audit'),('C05','8','New mask robustness result','docs/environment/presentation_study_20261129/robustness','pending_independent_audit'),('C06','12','Computed gradient residual7.8537%replay21.8329%hold;nottrue-gradienterror','precision_independent_verification.json','verified'),('C07','13','Old assistant30frames10visible20ambiguous;nodirectionscore','annotations/motion_review_20261127','verified_existing_review'),('C08','14','Related work distinctions and primary links','research_refresh.md','primary_sources_verified_20261129'),('C09','15','246CPUtests;7allocations2454sec92.025SUestimate','matrix_cpu_validation.json;job_accounting.json','verified')]
 with (HERE/'claims.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['claim_id','slides','claim','source','verification_status']);w.writerows(claims)
 assert all(sha(ROOT/rel)==value for rel,value in inputs.items()),'Original evidence changed during preparation'
 save(HERE/'source_manifest.json',{'source_scope':'Read-only verified project evidence; display copies only; no generation or guidance changes','source_files':inputs,'source_inputs_unchanged':True,'illustrative_selection':{'case_id':'official_899_start8','seed':0,'selected_view':1,'future_slot':4,'rule':'Original sentinel fixed before weight study; illustrative only','mask_coverage':coverage},'author_review':'unreviewed','course_policy':'not supplied','new_gpu_calls':0})
 print(json.dumps({'status':'prepared','slides':len(slides),'main':9,'source_files':len(inputs),'pending_result_slide':8},indent=2))
if __name__=='__main__':main()
