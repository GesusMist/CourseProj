#!/usr/bin/env python3
"""Render a compact repeatability figure from completed, hash-pinned evidence."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


summary=json.loads((SOURCE/'summary.json').read_text())
csv_path=SOURCE/'paired_output_differences.csv'
assert sha(csv_path)==summary['output_hashes'][csv_path.name]
with csv_path.open() as stream:rows=list(csv.DictReader(stream))
methods=('M0','B_anchor','M2')
colors={'M0':'#64748b','B_anchor':'#1565c0','M2':'#e06000'}
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8})
fig,ax=plt.subplots(figsize=(3.3,2.35),layout='constrained')
all_values=[]
for index,method in enumerate(methods):
    selected=sorted((r for r in rows if r['method']==method),key=lambda r:(r['case_id'],int(r['seed'])))
    assert len(selected)==summary['methods'][method]['case_seed_pairs']==6
    assert len({(r['case_id'],r['seed']) for r in selected})==len(selected)
    values=np.array([float(r['future_mae']) for r in selected])
    assert np.isfinite(values).all() and (values>=0).all()
    scenes=sorted({r['scene_id'] for r in selected})
    mean=float(np.mean([np.mean([float(r['future_mae']) for r in selected if r['scene_id']==scene]) for scene in scenes]))
    assert abs(mean-summary['methods'][method]['scene_equal_weight_mean']['future_mae'])<1e-12
    x=index+np.linspace(-.13,.13,len(values))
    ax.plot([index-.19,index+.19],[mean*1000]*2,color='black',lw=1.4,zorder=2,
            label='Mean over scene labels' if index==0 else None)
    ax.scatter(x,values*1000,s=24,color=colors[method],edgecolors='white',linewidths=.45,zorder=3)
    all_values.extend(values*1000)
ax.set_xticks(range(3),['M0','Anchor','M2'])
ax.set_ylabel('Future output difference\n(RGB L1 × $10^3$)')
ax.set_xlabel('6 matched case/seed pairs per method',fontsize=7)
ax.set_title('One same-setting repeat')
ax.set_xlim(-.42,2.42)
ax.set_ylim(-max(all_values)*.045,max(all_values)*1.12)
ax.grid(axis='y',alpha=.2)
ax.legend(loc='upper left',frameon=False,fontsize=6.7)
for suffix in ('png','pdf'):fig.savefig(HERE/('output_comparison_compact.'+suffix),dpi=300)
plt.close(fig)
manifest={'source_summary':str(SOURCE/'summary.json'),'source_summary_sha256':sha(SOURCE/'summary.json'),
    'source_csv':str(csv_path),'source_csv_sha256':sha(csv_path),'renderer_sha256':sha(__file__),
    'figure_size_inches':[3.3,2.35],'pair_points_per_method':6,
    'y_definition':'Mean absolute RGB output difference between original and repeated run, selected external camera, future slots 1–4, averaged over two branches; displayed multiplied by 1000',
    'mean_definition':'Average paired values within declared scene labels, then equally weight the three labels',
    'interpretation':'One observed repeat, not a variance distribution or action/quality score; method order and numerical-core bytes match, while the runner wrapper differs',
    'outputs':{name:sha(HERE/name) for name in ('output_comparison_compact.png','output_comparison_compact.pdf')}}
(HERE/'figure_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
print(json.dumps(manifest))
