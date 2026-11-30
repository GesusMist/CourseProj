#!/usr/bin/env python3
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
from analyze_robustness import regions
p=HERE/'robustness/results.json';data=json.loads(p.read_text());assert data['status']=='passed'
out=HERE/'robustness/figures';out.mkdir(exist_ok=True)
regions_order=['original','core_1px','core_3px','boundary_3px'];labels=['Original mask','1 px interior','3 px interior','3 px boundary']
rows=data['rows']; lookup={(x['case_id'],x['seed'],x['setting'],x['domain'],x['region']):x for x in rows}
units=sorted({(x['case_id'],x['seed']) for x in rows});colors={'M2_quarter':'#007f86','M2_full':'#bd5c35'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12.8,4.8))
for ax,metric,title in zip(axes,['background_drift_mean','pair_background_difference'],['Background drift (primary)','Pair disagreement (secondary)']):
 ax.axhline(0,color='#333333',linewidth=.8)
 for setting,offset in [('M2_quarter',-.12),('M2_full',.12)]:
  means=[]
  for n,region in enumerate(regions_order):
   values=[1000*(lookup[c,s,setting,'clamped_float01',region][metric]-lookup[c,s,'B_anchor','clamped_float01',region][metric]) for c,s in units]
   ax.scatter(n+offset+np.linspace(-.05,.05,6),values,color=colors[setting],alpha=.45,s=24)
   means.append(np.mean(values))
  ax.plot(np.arange(4)+offset,means,'D-',color=colors[setting],linewidth=1.7,markersize=6,label='Pair weight '+('0.25' if setting=='M2_quarter' else '1'))
 ax.set_xticks(range(4),labels,rotation=12);ax.set_title(title,loc='left',fontweight='bold');ax.set_ylabel('Pairing minus anchoring (RGB L1 × 10⁻³)');ax.grid(axis='y',alpha=.18)
fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc='upper left',bbox_to_anchor=(.055,.88),ncol=2,fontsize=10)
fig.suptitle('The mean disadvantage persists inside the background mask',fontsize=16,fontweight='bold',x=.05,ha='left')
fig.text(.05,.015,'Dots: all six existing window/seed units. Diamonds: descriptive means. Lower is better; no confidence intervals.\nFixed geometric subsets, same saved outputs; this does not validate action accuracy or new physical scenes.',fontsize=10,color='#444444')
fig.tight_layout(rect=[.02,.115,1,.92])
for ext in ['png','pdf','svg']:fig.savefig(out/('mask_robustness.'+ext),dpi=160)
plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(12,5.3))
for j,case in enumerate(['official_899_start8','official_1799_start23','official_18599_start14']):
 d=ROOT/'results/milestone2/strict_pilot_e345fbd3e50a20b3d9c4'/(case+'_seed0_M0')
 meta=json.loads((d/'pair.json').read_text())
 with np.load(d/'arrays.npz') as a:initial=np.transpose(a['initial'][meta['selected_view']],(1,2,0)); masks=regions(a['mask'])
 y,x=np.where(masks['original']);x0,x1=max(0,int(x.min())-12),min(320,int(x.max())+13);y0,y1=max(0,int(y.min())-12),min(192,int(y.max())+13)
 for row in [0,1]:
  ax=axes[row,j];ax.imshow(initial);overlay=np.zeros((*masks['original'].shape,4));overlay[masks['boundary_3px']]=[.95,.55,.1,.65];overlay[masks['core_3px']]=[0,.7,.6,.6];ax.imshow(overlay);ax.axis('off')
  if row==1:ax.set_xlim(x0,x1);ax.set_ylim(y1,y0)
  else:ax.set_title(case.replace('official_','')+' · view '+str(meta['selected_view'])+'\n'+str(int(masks['original'].sum()))+' pixels ('+format(100*masks['original'].mean(),'.2f')+'%)',fontsize=11)
fig.suptitle('Evaluation covers small, initial-image background regions',fontsize=16,fontweight='bold')
fig.legend(handles=[Patch(color='#00b399',label='3 px interior'),Patch(color='#f28c1a',label='3 px boundary')],ncol=2,loc='lower center',frameon=False)
fig.tight_layout(rect=[0,.07,1,.93])
for ext in ['png','pdf','svg']:fig.savefig(out/('mask_support.'+ext),dpi=160)
plt.close(fig)
files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir()) if f.is_file() and f.suffix in {'.png','.pdf','.svg'}}
(out/'provenance.json').write_text(json.dumps({'status':'generated','source_results_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'files':files,'visual_review':'pending','note':'Static scientific plots, no confidence intervals or new model measurements.'},indent=2)+'\n')
print(json.dumps(files,indent=2))
