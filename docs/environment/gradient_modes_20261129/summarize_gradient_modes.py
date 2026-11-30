#!/usr/bin/env python3
"""Readable tables and figure from independently audited local-response records."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
audit_path=HERE/'independent_verification.json';audit=json.loads(audit_path.read_text());assert audit['status']=='passed' and not audit['problems']
run_path=ROOT/'results/milestone2'/audit['run_id']/'run.json';assert hashlib.sha256(run_path.read_bytes()).hexdigest()==audit['run_sha256']
run=json.loads(run_path.read_text());out=HERE/'analysis';assert not out.exists();out.mkdir()
def make_row(r,paired=False):
 losses=r['losses'] if paired else r['response']['losses'];active=r['active_objective']
 row={'scope':'recombined_both_branches' if paired else 'one_branch_other_fixed','branch':None if paired else r['branch'],'objective':r['objective'],'gradient_mode':r['gradient_mode'],'step_size':r['step_size'],'active_objective':active,'active_actual_change':losses[active]['actual_change'],'active_percent_change':100*losses[active]['actual_change']/losses[active]['before']}
 for k in ('anchor','pair','total'):row[k+'_percent_change']=100*losses[k]['actual_change']/losses[k]['before']
 if not paired:
  for k in ('requested_delta_rms','realized_delta_rms','trust_bound','backoffs','fraction_latents_changed','status'):row[k]=r['response']['correction'][k]
 return row
single=[make_row(r) for r in run['probes']];paired=[make_row(r,True) for r in run['paired_responses']]
for name,rows in [('single_branch.csv',single),('recombined_pair.csv',paired)]:
 with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
counts={}
for scope,rows in [('single_branch',single),('recombined_pair',paired)]:
 counts[scope]={mode:{'conditions':sum(r['gradient_mode']==mode for r in rows),'active_objective_decreases':sum(r['gradient_mode']==mode and r['active_actual_change']<0 for r in rows)} for mode in ('exact_current_step','stop_gradient_denoiser')}
 key=lambda r:(r['branch'],r['objective'],r['step_size'])
 full={key(r):r for r in rows if r['gradient_mode']=='exact_current_step'};direct={key(r):r for r in rows if r['gradient_mode']=='stop_gradient_denoiser'}
 counts[scope]['matched_comparisons']={'total':len(full),'direct_worse_active_objective':sum(direct[k]['active_actual_change']>v['active_actual_change'] for k,v in full.items()),'direct_better_active_objective':sum(direct[k]['active_actual_change']<v['active_actual_change'] for k,v in full.items())}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(13,4.8));steps=[.001,.00025]
for ax,objective,metric,title in zip(axes,['anchor','combined','combined'],['anchor_percent_change','total_percent_change','anchor_percent_change'],['Anchoring objective: active loss','Combined objective: active loss','Combined objective: anchoring component']):
 ax.axhline(0,color='#333333',lw=.8)
 for mode,offset,color,label in [('exact_current_step',-.18,'#246386','Full computed gradient'),('stop_gradient_denoiser',.18,'#b46336','Skip denoiser derivative')]:
  values=[next(r[metric] for r in paired if r['objective']==objective and r['gradient_mode']==mode and r['step_size']==step) for step in steps]
  bars=ax.bar(np.arange(2)+offset,values,width=.34,color=color,label=label)
  for b,v in zip(bars,values):ax.annotate(f'{v:+.3f}%',(b.get_x()+b.get_width()/2,v),xytext=(0,5 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
 ax.set_xticks(range(2),['0.001','0.00025']);ax.set_xlabel('Requested step size');ax.set_title(title,fontsize=10.5,fontweight='bold',pad=12);ax.set_ylabel('Loss change (%)');ax.grid(axis='y',alpha=.15);ax.margins(y=.23)
fig.suptitle('Skipping the denoiser derivative does not consistently improve local response',fontsize=15,fontweight='bold',x=.04,ha='left')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.045,.89),ncol=2,frameon=False,fontsize=10)
fig.text(.04,.025,'Both branches recombined from saved clone decodes; one case, seed and denoising state. Negative is a loss decrease.\nSame requested strengths and trust bound; realized magnitudes differ after BF16 backoff. No solver advance or final-video claim.',fontsize=9,color='#444444')
fig.tight_layout(rect=[.015,.14,1,.80])
for ext in ('png','pdf','svg'):fig.savefig(out/('local_response_comparison.'+ext),dpi=150)
plt.close(fig)
summary={'status':'passed','audit_sha256':hashlib.sha256(audit_path.read_bytes()).hexdigest(),'run_sha256':audit['run_sha256'],'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'percentage_basis':'Recorded FP32 loss scalars; underlying energies independently checked in FP64. Do not compare to differently rounded percent denominators without matching basis.','scope':'Dependent conditions on one development case/seed/step, not population success rates.','counts':counts,'single_branch_rows':single,'paired_rows':paired,'limitations':['No complete rollout or action-accuracy measurement.','Different realized magnitudes after native BF16 backoff confound a pure direction comparison.','Frozen derivatives reused; this does not benchmark gradient-computation speed.','Smaller requested strengths do not guarantee monotonic actual objective behavior.']}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(counts,indent=2))
