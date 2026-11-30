#!/usr/bin/env python3
"""Build local scientific figures and a readable offline results overview."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).resolve().parent
HERE=OUT.parent
OLD=ROOT/'results/analysis/user_background_20261130'
NEW=ROOT/'results/analysis/user_background_new_generation_20261130'
OLD_SHA='fa7274a244e3f991b9265d236b70ec8becda4f563ad23ac9510095db63436ab0'
TEMP_SHA='8e1fff9dcb8438713342aa4ec2af53e7c789f03950c49df8df1c0b69e3f3978d'
MASK_SHA='fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
FRIENDLY_SHA='2f2431b571d62d23a945e85aa02148568171955c3e3fac8527d41bb75130f9f1'
COLORS={'M0':'#aeb9c0','B_anchor':'#344b5e','M2_full':'#bd513e','M2_quarter':'#167e86','M2_pair_quarter':'#167e86'}
LABELS={'M0':'Unguided (M0)','B_anchor':'Anchoring','M2_full':'Full pairing','M2_quarter':'Quarter pairing','M2_pair_quarter':'Quarter pairing'}
CASES=['official_899_start8','official_1799_start23','official_18599_start14']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
                     'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'cs689-user-background-20261130',
                     'savefig.facecolor':'white','axes.facecolor':'white'})


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def csvread(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))
def esc(x):return html.escape(str(x))
def one(rows,**criteria):
    match=[r for r in rows if all(r.get(k)==v for k,v in criteria.items())]
    if len(match)!=1:raise ValueError('Ambiguous/missing figure data: '+str(criteria))
    return match[0]
def numeric(x,places=6):return f'{float(x):.{places}f}'
def signed(x,places=4):return f'{float(x):+.{places}f}%'
def writecsv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def savefig(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight',metadata={'Date':None})
    plt.close(fig)


def mask_sensitivity(old):
    scopes=[('Historical mask / original camera','historical','historical_preferred'),
            ('Your mask / preferred camera','user','user_preferred'),
            ('Your masks / equal camera mean','user','both_external_equal')]
    selected=[]
    for caption,version,scope in scopes:
        for method in ('M2_full','M2_pair_quarter'):
            for metric in ('drift_mean','pair_gap'):
                r=one(old['aggregate_contrasts'],group='strict_matrix',method=method,reference_method='B_anchor',
                      mask_version=version,view_scope=scope,metric=metric)
                assert r['cases']==3 and r['case_seed_units']==6
                selected.append({'measurement':caption,'mask_version':version,'view_scope':scope,'method':method,
                                 'metric':metric,'value':r['value'],'anchoring_reference':r['reference'],'absolute_change':r['delta'],
                                 'relative_percent_change':r['percent_change'],'units_lower':r['units_better'],'units_higher':r['units_worse']})
    fig,axes=plt.subplots(2,2,figsize=(14,8),gridspec_kw={'height_ratios':[1.25,1]})
    for column,(metric,title) in enumerate([('drift_mean','Drift from observed input'),('pair_gap','Difference between branches')]):
        for lower in (False,True):
            ax=axes[int(lower),column];current=scopes[1:] if lower else scopes
            points=[]
            for j,(caption,version,scope) in enumerate(current):
                for method,offset,marker in [('M2_full',-.12,'o'),('M2_pair_quarter',.12,'D')]:
                    row=one(selected,mask_version=version,view_scope=scope,method=method,metric=metric)
                    value=row['relative_percent_change'];points.append(value)
                    ax.scatter(value,j+offset,s=50,c=COLORS[method],marker=marker,zorder=3,
                               label=LABELS[method] if j==0 else None)
                    # Fixed right-side numbers make small values readable without changing their positions.
                    ax.text(1.02,j+offset,signed(value,4),transform=ax.get_yaxis_transform(),va='center',
                            fontsize=9,color=COLORS[method],clip_on=False)
            low=min(0,min(points));high=max(0,max(points));span=max(high-low,.01)
            ax.set_xlim(low-.12*span,high+.15*span)
            ax.axvline(0,color='#6b7781',lw=1);ax.grid(axis='x',color='#e2e7eb',lw=.8)
            ax.set_yticks(range(len(current)),[x[0] for x in current] if column==0 else ['']*len(current));ax.set_ylim(len(current)-.55,-.55)
            ax.set_xlabel('Relative change from anchoring (%)')
            ax.set_title(title+('\nUser-mask detail' if lower else '\nFull scale'),loc='left',pad=11)
            if lower:ax.text(0,-.26,'Magnified horizontal axis; the same values as above.',transform=ax.transAxes,fontsize=9,color='#52616b')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,bbox_to_anchor=(.54,1.01),frameon=False)
    fig.suptitle('The same videos score differently when the measured region changes',x=.53,y=1.065,fontsize=16)
    fig.text(.02,.005,'Identical saved predictions; 3 development windows × 2 seeds. Negative values are lower. No uncertainty interval or significance claim.',fontsize=10)
    fig.subplots_adjust(left=.24,right=.90,wspace=.40,hspace=.65,top=.89,bottom=.14)
    savefig(fig,'same_videos_different_masks');writecsv(OUT/'data/mask_sensitivity_values.csv',selected)
    return selected


def temporal_figure(temporal):
    rows=[r for r in temporal['aggregates'] if r['branch']=='branch_mean' and r['view_scope']=='both_external_equal']
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.3),sharey=True)
    quantities=[('R0','Starting-frame discrepancy','#6c7798'),('Dobs','Later frames vs input','#dc9460'),('Dself','Later frames vs generated start','#4c9b97')]
    for ax,(campaign,title,methods) in zip(axes,[('strict_matrix','Short strict study: 3 windows × 2 seeds',['M0','B_anchor','M2_full','M2_pair_quarter']),
                                               ('long_rollout','Five-second study: 1 window × 1 seed',['M0','B_anchor','M2_full'])]):
        x=np.arange(len(methods));width=.24
        for j,(key,label,color) in enumerate(quantities):
            values=[one(rows,campaign=campaign,method_label=m)[key] for m in methods]
            bars=ax.bar(x+(j-1)*width,values,width,color=color,label=label,zorder=3)
            ax.bar_label(bars,labels=[f'{v:.4f}' for v in values],fontsize=7.5,padding=3,rotation=90)
        ax.set_xticks(x,[LABELS[m] for m in methods],rotation=15,ha='right');ax.set_title(title,loc='left',pad=12)
        ax.grid(axis='y',color='#e2e7eb',zorder=0);ax.set_ylim(0,.042)
        ax.set_ylabel('Mean absolute RGB difference (0–1 image scale)')
    fig.suptitle('Input mismatch and within-video change are separate measurements',fontsize=16,y=1.05)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(top=.82,bottom=.25,wspace=.18)
    fig.text(.04,.02,'Static generated-start control: repeat V₀ → drift from input = R₀; within-video change = 0. It does not respond to actions.\nThese are separate L1 statistics, not stacked/additive error components. Both panels use the user masks; their sample sizes differ.',fontsize=10)
    savefig(fig,'starting_frame_and_temporal_change')
    export=[{k:r[k] for k in ('campaign','method_label','cases','case_seed_units','R0','Dobs','Dself')} for r in rows]
    writecsv(OUT/'data/temporal_values.csv',export);return export


def new_generation_figures(summary,unit_rows):
    aggregates=[r for r in summary['aggregates'] if r['view_scope']=='both_external_equal']
    units=[r for r in unit_rows if r['generation']=='new' and r['view_scope']=='both_external_equal']
    assert len(units)==18
    fig,axes=plt.subplots(2,2,figsize=(13,10),gridspec_kw={'height_ratios':[1,1.8]})
    order=[('reused_M0','M0'),('new','B_anchor'),('new','M2_full'),('new','M2_quarter')]
    comparison=[]
    for column,(metric,title) in enumerate([('Dobs','Drift from observed input'),('pair_gap','Difference between branches')]):
        ax=axes[0,column];values=[one(aggregates,generation=g,method=m)[metric] for g,m in order]
        bars=ax.bar(range(4),values,color=[COLORS[m] for _,m in order],width=.65,zorder=3)
        bars[0].set_hatch('//')
        ax.bar_label(bars,labels=[f'{v:.6f}' for v in values],padding=4,fontsize=9)
        ax.set_xticks(range(4),['Reused M0','New anchoring','New full pair','New quarter pair'],rotation=18,ha='right')
        ax.set_ylim(0,max(values)*1.24);ax.set_ylabel('Mean absolute RGB difference');ax.set_title(title+' — six-unit mean',loc='left')
        ax.grid(axis='y',color='#e2e7eb',zorder=0)
        ax=axes[1,column];identities=[(c,s) for c in CASES for s in (0,1)];points=[]
        for j,(case,seed) in enumerate(identities):
            anchor=one(units,case_id=case,seed=str(seed),method='B_anchor')
            for method,offset,marker in [('M2_full',-.12,'o'),('M2_quarter',.12,'D')]:
                value=float(one(units,case_id=case,seed=str(seed),method=method)[metric]);reference=float(anchor[metric])
                percent=100*(value/reference-1);points.append(percent)
                ax.scatter(percent,j+offset,c=COLORS[method],s=45,marker=marker,zorder=3,label=LABELS[method] if j==0 else None)
                ax.text(1.02,j+offset,signed(percent,3),transform=ax.get_yaxis_transform(),va='center',fontsize=8.5,color=COLORS[method],clip_on=False)
                comparison.append({'case_id':case,'seed':seed,'method':method,'metric':metric,'value':value,'new_anchor_reference':reference,'relative_percent_change':percent})
        for method,offset,marker in [('M2_full',-.12,'o'),('M2_quarter',.12,'D')]:
            row=one(summary['aggregate_contrasts'],comparison='new_method_vs_new_anchor',method=method,view_scope='both_external_equal',metric=metric)
            percent=row['percent_change'];points.append(percent)
            ax.scatter(percent,6.3+offset,c=COLORS[method],s=80,marker=marker,zorder=3,edgecolors='#1b2930')
            ax.text(1.02,6.3+offset,signed(percent,3),transform=ax.get_yaxis_transform(),va='center',fontsize=9,color=COLORS[method],clip_on=False)
        lo=min(0,min(points));hi=max(0,max(points));span=max(hi-lo,.01)
        ax.set_xlim(lo-.12*span,hi+.15*span);ax.axvline(0,color='#6b7781',lw=1);ax.axhline(5.65,color='#c0c8ce',lw=1)
        labels=[c.split('_')[1]+' / frame '+c.rsplit('start',1)[1]+' / seed '+str(s) for c,s in identities]+['From six-unit means']
        ax.set_yticks(list(range(6))+[6.3],labels if column==0 else ['']*7);ax.set_ylim(6.8,-.55);ax.set_xlabel('Relative change from new anchoring (%)')
        ax.grid(axis='x',color='#e2e7eb');ax.set_title(title+' — each matched unit',loc='left',pad=12)
    h,l=axes[1,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=2,bbox_to_anchor=(.56,1.005),frameon=False)
    fig.suptitle('New predictions generated using both user-marked camera regions',fontsize=16,y=1.045)
    fig.subplots_adjust(left=.19,right=.90,hspace=.53,wspace=.58,top=.91,bottom=.11)
    fig.text(.03,.015,'Six development units = 3 windows × 2 seeds. Both cameras contribute equally after normalization by their own mask sizes.\nM0 is reused, with one exact technical bridge. Both technical pairs are excluded. Bottom mean-row percentages compare aggregated means, not average percentages.',fontsize=10)
    savefig(fig,'new_generation_outcomes');writecsv(OUT/'data/new_generation_figure_values.csv',comparison)
    writecsv(OUT/'data/new_generation_aggregate_values.csv',aggregates)
    return aggregates


def figure(name,caption):
    return f'<figure><a href="figures/{name}.svg"><img src="figures/{name}.png" alt="{esc(caption)}" loading="lazy"></a><figcaption>{esc(caption)} <a href="figures/{name}.svg">SVG</a> · <a href="figures/{name}.png">PNG</a></figcaption></figure>'


def table(headers,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def all_cases_table(rows,catalog):
    out=[]
    for number,case in enumerate(catalog['cases'],1):
        cid=case['case_id'];label=f'{number}. Episode {case["episode_id"]}, frame {case["source_frame_index"]}'
        for method in ('M0','B_anchor','M2'):
            row=one(rows,case_id=cid,method=method)
            label_method='Full pairing' if method=='M2' else LABELS[method]
            out.append([label,label_method,row['seed_count'],numeric(row['both_views_drift']),numeric(row['both_views_pair_gap']),
                        row['view0_mask_pixels']+' / '+row['view1_mask_pixels'],
                        'Copied within episode' if row['view0_mask_origin']=='inherited' else 'Direct drawing',
                        'Provided example' if cid.startswith('exploratory') else 'Recorded DROID'])
    return table(['Editor case','Method','Seeds','Drift','Pair gap','Selected pixels (cam0 / cam1)','Mask origin','Source'],out)



def video_gallery(summary):
    run=ROOT/'results/milestone2'/Path(summary['run_path']).name
    if run.resolve()!=Path(summary['run_path']).resolve():raise ValueError('New run does not map into portable project layout')
    record=read(run/'run.json');assert record['status']=='completed'
    cards={};controls=[];files=[]
    for pair_id in record['pairs']:
        folder=run/pair_id;pair=read(folder/'pair.json')
        assert pair['status']=='completed'
        videos={}
        for artifact in pair['artifacts']:
            if not artifact['path'].endswith('.mp4'):continue
            path=folder/artifact['path'];assert sha(path)==artifact['sha256']
            href=os.path.relpath(path,OUT)
            videos[artifact['path']]=href
            files.append({'path':str(path.relative_to(ROOT)),'relative_html_path':href,'sha256':artifact['sha256'],
                          'bytes':path.stat().st_size,'pair_id':pair_id,'method':pair['method'],
                          'case_id':pair['case_id'],'seed':pair['seed'],'technical_control':pair['technical_control']})
        assert set(videos)=={f'{b}_view{v}.mp4' for b in ('a','b') for v in range(3)}
        if pair['technical_control']:
            links=' · '.join(f'<a href="{esc(videos[f"{b}_view{v}.mp4"])}">{b.upper()} camera {v}</a>' for v in range(3) for b in ('a','b'))
            controls.append(f'<p><strong>{esc(pair["method"])}</strong> — {links}</p>')
        else:
            tiles=[]
            for view in (0,1):
                for branch,name in [('a','Recorded-action replay'),('b','Held pose')]:
                    href=videos[f'{branch}_view{view}.mp4']
                    tiles.append(f'<div class="video-tile"><p>Camera {view} · {name}</p><video controls preload="none" playsinline><source src="{esc(href)}" type="video/mp4"></video><a href="{esc(href)}">Open MP4</a></div>')
            wrist=' · '.join(f'<a href="{esc(videos[f"{b}_view2.mp4"])}">Wrist camera: {name}</a>' for b,name in [('a','replay'),('b','held pose')])
            cards[(pair['case_id'],pair['seed'],pair['method'])]=f'<div class="method-videos"><h4>{esc(LABELS[pair["method"]])}</h4><div class="video-grid">'+''.join(tiles)+f'</div><p class="small">{wrist}</p></div>'
    assert len(files)==120 and len(cards)==18 and len(controls)==2
    groups=[]
    for case in CASES:
        for seed in (0,1):
            label=f'Episode {case.split("_")[1]}, frame {case.rsplit("start",1)[1]} · seed {seed}'
            groups.append('<details class="video-unit"><summary>'+esc(label)+'</summary>'+''.join(cards[(case,seed,m)] for m in ('B_anchor','M2_full','M2_quarter'))+'</details>')
    output='<h3>Watch the new short predictions</h3><p>Each clip contains five frames at 5 FPS: one-second playback, with four future slots spanning 0.8 seconds from the first frame. Expand a unit below to compare the methods. Camera 0 and camera 1 receive guidance; wrist videos are linked for context. Branch A replays the recorded poses; branch B holds the starting pose.</p>'+''.join(groups)
    output+='<details class="video-unit"><summary>Technical controls — excluded from scientific averages</summary><p>First unit only: an unguided reproduction and active zero-pair recovery. A = replay; B = held pose.</p>'+''.join(controls)+'</details>'
    return output,files


def build_html(old_values,temporal_values,friendly,catalog,new_summary,new_aggs,draft,gallery_html=""):
    full=one(old_values,mask_version='user',view_scope='both_external_equal',method='M2_full',metric='drift_mean')
    gap=one(old_values,mask_version='user',view_scope='both_external_equal',method='M2_full',metric='pair_gap')
    quarter=one(old_values,mask_version='user',view_scope='both_external_equal',method='M2_pair_quarter',metric='drift_mean')
    qgap=one(old_values,mask_version='user',view_scope='both_external_equal',method='M2_pair_quarter',metric='pair_gap')
    head='Draft — awaiting audited new-generation results' if draft else 'Results updated with your marked backgrounds'
    fragments=[f'<header><p class="eyebrow">CS689 · November 30, 2026 · exploratory development study</p><h1>{head}</h1><p>Your 18 drawings define 30 camera masks after 12 exact copies across repeated-episode windows. Every selected pixel is retained. This page separates measuring existing videos from generating new ones.</p></header>',
      '<nav><a href="#old">Rescored videos</a><a href="#temporal">Starting frame and motion</a><a href="#new">New predictions</a><a href="#cases">All 15 inputs</a><a href="#evidence">Data and checks</a></nav>',
      '<main><section class="intro"><h2>What the scores mean</h2><p><strong>Drift</strong> is the average pixel difference between later frames and the observed starting image inside the selected region. <strong>Pair gap</strong> is the difference between the two predicted action branches inside that region. Lower values mean less image change or disagreement; they do not establish robot-action accuracy. Image values run from 0 to 1.</p><p><strong>Anchoring</strong> encourages each background to remain close to its input. <strong>Full pairing</strong> also encourages the two branches to agree, with weight 1. <strong>Quarter pairing</strong> uses weight 0.25. The unguided model is <strong>M0</strong>.</p></section>',
      '<section id="old"><p class="eyebrow">Existing predictions · new measurement regions</p><h2>Changing the measured region changes the size of the reported effects</h2>',
      f'<p>On the strict six-unit comparison, full pairing has <strong>{signed(full["relative_percent_change"])} drift</strong> and <strong>{signed(gap["relative_percent_change"])} pair gap</strong> relative to anchoring when both user-marked cameras are averaged equally. Quarter pairing changes them by <strong>{signed(quarter["relative_percent_change"])} and {signed(qgap["relative_percent_change"])}</strong>. These are the same saved videos; no predictions changed during rescoring.</p>',
      figure('same_videos_different_masks','Relative change from anchoring for the same strict outputs. Upper panels show the full scale; lower panels magnify the user-mask values. Numbers remain explicit.'),
      table(['Measurement','Pairing','Metric','Value','Anchor reference','Absolute change','Relative change'],[[r['measurement'],LABELS[r['method']],'Drift' if r['metric']=='drift_mean' else 'Pair gap',numeric(r['value'],9),numeric(r['anchoring_reference'],9),f'{r["absolute_change"]:+.9f}',signed(r['relative_percent_change'])] for r in old_values]),
      '<p class="note">The strict comparison contains three existing development windows and two seeds each. The historical-mask column uses the original selected camera; the user-preferred column changes the region on the preferred camera; the both-camera column also changes camera aggregation. None is a new independent scene sample.</p></section>',
      '<section id="temporal"><p class="eyebrow">Existing predictions · separate temporal diagnostic</p><h2>Some difference from the input is already present in the generated starting frame</h2><p><strong>R₀</strong> compares generated frame zero with the observed input. <strong>Dobs</strong> compares later frames with that input. <strong>Dself</strong> compares later frames with the video’s own generated frame zero. These statistics answer different questions and are not additive error components.</p>',
      figure('starting_frame_and_temporal_change','Separate, zero-based bars for starting-frame discrepancy, input-referenced drift, and within-video change. Short and long samples have different sizes.'),
      table(['Sample','Method','Cases / units','R₀','Dobs','Dself'],[[r['campaign'],LABELS[r['method_label']],f'{r["cases"]} / {r["case_seed_units"]}',numeric(r['R0'],8),numeric(r['Dobs'],8),numeric(r['Dself'],8)] for r in temporal_values]),
      '<p class="note">A video that simply repeats its generated starting frame has Dobs = R₀ and Dself = 0. That is a static control, not successful action prediction. Do not subtract R₀ to manufacture a corrected drift score or assign fractions of error to these quantities.</p></section>',
      '<section id="new"><p class="eyebrow">New predictions · revised two-camera guidance</p><h2>Using your masks during generation</h2>']
    if draft:
        fragments.append('<p>The bounded run is in progress or awaiting its independent native-output audit. Results will be added after completion and verification; no outcome is assumed here.</p>')
    else:
        controls=new_summary['excluded_technical_pairs'];assert controls==2
        fragments.append('<p>The model generated 18 new scientific pairs: anchoring, full pairing, and quarter pairing on each of six input–seed units. Both external camera regions contribute equally. One unguided reproduction check and one active zero-pair check were also run and excluded from the averages. All six historical M0 pairs are reused; only the first unit was freshly reproduced as the technical bridge.</p>')
        anchor_drift=one(new_summary['aggregate_contrasts'],comparison='new_anchor_vs_reused_M0',method='B_anchor',view_scope='both_external_equal',metric='Dobs')
        anchor_gap=one(new_summary['aggregate_contrasts'],comparison='new_anchor_vs_reused_M0',method='B_anchor',view_scope='both_external_equal',metric='pair_gap')
        fragments.append(f'<p>New anchoring changes mean drift by <strong>{signed(anchor_drift["percent_change"])}</strong> and pair gap by <strong>{signed(anchor_gap["percent_change"])}</strong> relative to the reused unguided baseline. Drift is lower in <strong>{anchor_drift["units_better"]} of 6 units</strong>; this does not imply both measures improve.</p>')
        pieces=[]
        for method in ('M2_full','M2_quarter'):
            drift=one(new_summary['aggregate_contrasts'],comparison='new_method_vs_new_anchor',method=method,view_scope='both_external_equal',metric='Dobs')
            gap=one(new_summary['aggregate_contrasts'],comparison='new_method_vs_new_anchor',method=method,view_scope='both_external_equal',metric='pair_gap')
            joint=one(new_summary['both_metrics_counts'],comparison='new_method_vs_new_anchor',method=method,view_scope='both_external_equal')
            pieces.append(f'{LABELS[method]} changes mean drift by <strong>{signed(drift["percent_change"])}</strong> and pair gap by <strong>{signed(gap["percent_change"])}</strong> relative to new anchoring; both measures are lower in <strong>{joint["both_primary_metrics_better"]} of 6 units</strong>.')
        fragments.append('<p>'+' '.join(pieces)+'</p>')
        fragments.append(figure('new_generation_outcomes','Upper panels show absolute means from zero; lower panels retain every unit’s paired contrast. Negative relative changes are lower. Historical M0 is explicitly reused.'))
        fragments.append(table(['Generation','Method','Drift (Dobs)','Pair gap','R₀','Dself'],[[r['generation'],LABELS[r['method']],numeric(r['Dobs'],9),numeric(r['pair_gap'],9),numeric(r['R0'],9),numeric(r['Dself'],9)] for r in new_aggs]))
        contrasts=[r for r in new_summary['aggregate_contrasts'] if r['comparison']=='new_vs_old_same_user_masks' and r['view_scope']=='both_external_equal' and r['metric'] in ('Dobs','pair_gap')]
        fragments.append('<h3>New versus old generation, measured with the same user masks</h3>')
        fragments.append(table(['Method','Metric','Old output','New output','Relative change'],[[LABELS[r['method']],'Drift' if r['metric']=='Dobs' else 'Pair gap',numeric(r['reference'],9),numeric(r['value'],9),signed(r['percent_change'])] for r in contrasts]))
        fragments.append(gallery_html)
        fragments.append('<p class="note">The generation update changes both region support and the number of guided cameras. This comparison evaluates that combined objective change; it does not isolate mask quality. These are short five-frame predictions with four future slots, not new five-second rollouts. Masks remain fixed over time. No held-action ground truth or independent action-accuracy claim is added.</p>')
    fragments += ['</section><section id="cases"><p class="eyebrow">All 15 existing inputs · historical generation rescored</p><h2>Every input remains visible</h2><p>The following table contains all 45 case–method rows from 75 historical pairs, with each case’s available seeds averaged first. Both user-marked cameras receive equal weight. These older default-backend campaigns are kept separate from the strict six-unit comparison and the new generation study.</p>',all_cases_table(friendly,catalog),
      '<p><a href="data/historical_case_summary.csv">Download the full CSV, including each camera separately</a>.</p><p class="note">The 15 inputs are windows and layouts, not 15 independently verified physical scenes. Five provided examples retain unvalidated later-frame provenance and action alignment; no factual-reference score is inferred for them. The twelve copied regions preserve the exact same camera coordinates requested by the user, without registration or a new temporal-invariance claim.</p></section>',
      '<section id="evidence"><h2>Data and verification</h2><p>Raw user data, historical masks, cohorts, and earlier results were preserved. Seven nonempty drawings retained their original UI “draft” metadata; the user’s explicit instruction authorizes their use separately. All selections follow earlier outputs, so this is exploratory development research.</p><ul>',
      '<li><a href="data/mask_sensitivity_values.csv">Figure 1 values</a> and <a href="data/temporal_values.csv">Figure 2 values</a></li>',
      '<li><a href="data/historical_summary.json">Historical rescoring summary</a> · <a href="data/historical_rescoring_audit.json">Independent rescoring audit</a></li>',
      '<li><a href="data/temporal_summary.json">Temporal summary</a> · <a href="data/temporal_audit.json">Full independent temporal audit</a></li>']
    if not draft:
        fragments += ['<li><a href="data/new_generation_summary.json">New-generation summary</a> · <a href="data/new_generation_native_audit.json">Independent native-output audit</a> · <a href="data/new_generation_summary_audit.json">Independent summary audit</a></li>',
                      '<li><a href="data/new_generation_per_unit.csv">New and old per-unit metrics</a> · <a href="data/new_generation_contrasts.csv">Matched contrasts</a> · <a href="data/new_generation_figure_values.csv">Figure 3 values</a></li>']
    fragments += ['<li><a href="report_manifest.json">Report input and figure hashes</a></li></ul><p class="small">This local page uses no external assets, scripts, server, or network connection. PNG and SVG figures were created with Matplotlib from the audited numerical records.</p></section></main><footer>CS689 · User background study · November 30, 2026</footer>']
    style='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#edf2f5;color:#162c3b;font:16px/1.6 system-ui,sans-serif}header{background:#183647;color:#fff;padding:36px max(24px,calc((100vw - 1360px)/2));}h1{font-size:34px;line-height:1.2;max-width:950px;margin:10px 0 20px}header p{max-width:1040px}nav{display:flex;flex-wrap:wrap;gap:18px;background:white;border-bottom:1px solid #c5d1d8;padding:14px max(24px,calc((100vw - 1360px)/2));}a{color:#006d76;text-underline-offset:3px}main{max-width:1400px;margin:auto;padding:24px}section{background:white;padding:26px;margin-bottom:24px;border:1px solid #d7e0e5;border-radius:10px;scroll-margin-top:12px}h2{font-size:26px;line-height:1.3;margin:4px 0 16px}h3{font-size:20px;margin-top:28px}.eyebrow{font-size:13px;font-weight:650;letter-spacing:.06em;text-transform:uppercase;opacity:.85;margin:0 0 5px}.note{background:#edf5f7;border-left:4px solid #408b94;padding:14px 18px;font-size:15px}.small,figcaption{font-size:14px;color:#506371}.video-unit{border:1px solid #d3dfe5;border-radius:8px;padding:14px;margin:14px 0}.video-unit summary{cursor:pointer;font-weight:650}.method-videos{border-top:1px solid #e1e7ea;margin-top:16px;padding-top:4px}.method-videos h4{font-size:18px;margin:12px 0}.video-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.video-tile p{font-size:13px;margin:0 0 5px}.video-tile video{width:100%;background:#172e3f}.video-tile a{font-size:13px}.table-wrap{overflow:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45}th,td{padding:10px 12px;border-bottom:1px solid #dae3e8;text-align:left;white-space:nowrap}th{background:#eaf1f4;color:#23404f}tbody tr:nth-child(even){background:#f7f9fa}figure{margin:24px 0 30px}figure img{width:100%;height:auto;display:block}figcaption{margin:10px 0}footer{max-width:1400px;margin:auto;padding:10px 24px 28px;font-size:14px;color:#526874}@media(max-width:700px){.video-grid{grid-template-columns:repeat(2,minmax(0,1fr))}main{padding:12px}section{padding:18px}h1{font-size:28px}h2{font-size:23px}header{padding:24px}nav{padding:12px;gap:10px 18px}}'''
    page='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src \'self\' file:; media-src \'self\' file:; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'"><title>Background study — updated results</title><style>'+style+'</style></head><body>'+''.join(fragments)+'</body></html>'
    (OUT/'index.html').write_text(page)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--draft',action='store_true');args=parser.parse_args()
    if (OUT/'report_manifest.json').exists() and read(OUT/'report_manifest.json')['status']=='completed':raise RuntimeError('Completed report is frozen; preserve its bytes')
    (OUT/'figures').mkdir(exist_ok=True);(OUT/'data').mkdir(exist_ok=True)
    pins={}
    def pin(path,expected=None):
        actual=sha(path)
        if expected is not None and actual!=expected:raise ValueError('Changed report input: '+str(path))
        pins[str(Path(path).relative_to(ROOT))]=actual;return actual
    old=read(OLD/'summary.json');pin(OLD/'summary.json',OLD_SHA)
    temporal=read(OLD/'temporal_diagnostic/summary.json');pin(OLD/'temporal_diagnostic/summary.json',TEMP_SHA)
    masks=read(ROOT/'annotations/user_background_20261130/manifest.json');pin(ROOT/'annotations/user_background_20261130/manifest.json',MASK_SHA)
    friendly_path=HERE/'historical_case_summary.csv';pin(friendly_path,FRIENDLY_SHA);friendly=csvread(friendly_path)
    assert len(friendly)==45 and len({r['case_id'] for r in friendly})==15
    catalog_path=ROOT/'annotations/background_review_20261130/catalog.json';pin(catalog_path);catalog=read(catalog_path)
    for name,expected_summary in [('independent_cpu_rescoring_verification.json',OLD_SHA),('independent_temporal_verification.json',TEMP_SHA)]:
        audit=read(HERE/name);pin(HERE/name)
        assert audit['status']=='passed' and not audit['problems']
        assert audit.get('producer_summary_sha256',audit.get('source_summary_sha256'))==expected_summary
    copies={OLD/'summary.json':'historical_summary.json',OLD/'temporal_diagnostic/summary.json':'temporal_summary.json',
            HERE/'independent_cpu_rescoring_verification.json':'historical_rescoring_audit.json',
            HERE/'independent_temporal_verification.json':'temporal_audit.json',friendly_path:'historical_case_summary.csv'}
    new_summary=None;new_aggs=None;gallery_html="";gallery_files=[]
    if not args.draft:
        new_summary=read(NEW/'summary.json');summary_sha=pin(NEW/'summary.json','e3c40cf5113d9036478a5cabf36adc85d8b22672a63f5d832f0851e11125bb8c')
        derived_audit_path=HERE/'independent_new_summary_verification.json';derived_audit=read(derived_audit_path);pin(derived_audit_path)
        assert derived_audit['status']=='passed' and not derived_audit['problems'] and derived_audit['summary_sha256']==summary_sha
        assert new_summary['status']=='passed' and new_summary['mask_manifest_sha256']==MASK_SHA
        assert (new_summary['new_main_pairs'],new_summary['excluded_technical_pairs'],new_summary['unique_case_seed_units'])==(18,2,6)
        audit_path=Path(new_summary['independent_native_audit_path']);audit=read(audit_path);pin(audit_path,new_summary['independent_native_audit_sha256'])
        assert audit['status']=='passed' and not audit['problems'] and audit['run_sha256']==new_summary['run_sha256']
        checksum=read(NEW/'output_hashes.json');pin(NEW/'output_hashes.json')
        for name in ('summary.json','per_unit.csv','contrasts.csv'):pin(NEW/name,checksum[name])
        units=csvread(NEW/'per_unit.csv')
        new_aggs=new_generation_figures(new_summary,units)
        gallery_html,gallery_files=video_gallery(new_summary)
        for video in gallery_files:pin(ROOT/video['path'],video['sha256'])
        (OUT/'data/video_gallery_manifest.json').write_text(json.dumps(gallery_files,indent=2)+'\n')
        copies.update({NEW/'summary.json':'new_generation_summary.json',audit_path:'new_generation_native_audit.json',
                       derived_audit_path:'new_generation_summary_audit.json',
                       NEW/'per_unit.csv':'new_generation_per_unit.csv',NEW/'contrasts.csv':'new_generation_contrasts.csv'})
    old_values=mask_sensitivity(old);temporal_values=temporal_figure(temporal)
    for source,destination in copies.items():shutil.copyfile(source,OUT/'data'/destination)
    build_html(old_values,temporal_values,friendly,catalog,new_summary,new_aggs,args.draft,gallery_html)
    for path,digest in pins.items():assert sha(ROOT/path)==digest
    manifest={'status':'draft_waiting_for_new_generation_audit' if args.draft else 'completed','created_utc':datetime.now(timezone.utc).isoformat(),
              'scope':'Local research results overview; historical rescoring, separate temporal diagnostics, and audited new guidance generation kept distinct. No presentation/slides.',
              'inputs':pins,'old_strict_units':6,'historical_case_table_rows':45,'historical_case_count':15,
              'new_generation_included':not args.draft,'linked_video_count':len(gallery_files),'video_link_scope':'Project-relative paths; preserve results/milestone2 alongside docs in the downloadable review ZIP. Native arrays are not required by this HTML.','plotting_library':'Matplotlib '+matplotlib.__version__,
              'plot_choices':['Linear axes and zero reference; explicitly labeled magnified user-mask detail.','All absolute-value bars start at zero.','No error bars or confidence claims from the small development set.','Separate R0/Dobs/Dself bars, never stacked or assigned additive fractions.'],
              'members':[{'path':str(p.relative_to(OUT)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='report_manifest.json' and '__pycache__' not in p.parts]}
    (OUT/'report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'status':manifest['status'],'html':str(OUT/'index.html'),'figures':len(list((OUT/'figures').glob('*.png'))),'manifest_sha256':sha(OUT/'report_manifest.json')}))


if __name__=='__main__':main()
