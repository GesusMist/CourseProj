#!/usr/bin/env python3
"""Explain the fixed-mask metric on an illustrative original baseline 899/seed0 case.

Saved arrays only; no model inference or human ratings. Crop uses only the frozen
input mask bounding box. Every difference map uses the same explicit RGB01 scale.
"""
from pathlib import Path
import hashlib
import json
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_pilot import load_pair

OUT = Path(__file__).resolve().parent
RUN = ROOT / 'results/milestone2/pilot_a7a01624017344a5e44d'
CASE, SEED, VIEW = 'official_899_start8', 0, 1
METHODS = [('M0', 'Unguided'), ('B_anchor', 'Independent anchor'), ('M2', 'Paired locality')]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows = []
for method, label in METHODS:
    source = RUN / f'{CASE}_seed{SEED}_{method}' / 'pair.json'
    metadata, arrays = load_pair(source)
    assert metadata['selected_view'] == VIEW
    mask = np.asarray(arrays['mask'], dtype=bool)
    if not rows:
        initial = arrays['initial'][VIEW].transpose(1, 2, 0)
        fixed_mask = mask.copy()
    else:
        assert np.array_equal(mask, fixed_mask)
        assert np.array_equal(initial, arrays['initial'][VIEW].transpose(1, 2, 0))
    difference = np.abs(arrays['generated_a'][VIEW, 1:].astype(np.float64) -
                        arrays['generated_b'][VIEW, 1:].astype(np.float64)).mean(axis=(0, 1))
    rows.append({'method': method, 'label': label, 'difference': difference,
                 'mask_mean': float(difference[mask].mean()),
                 'pair_metadata': str(source.relative_to(ROOT)), 'pair_metadata_sha256': sha(source),
                 'arrays_sha256': metadata['arrays_sha256']})
y, x = np.nonzero(fixed_mask)
x0, x1 = max(0, x.min()-8), min(fixed_mask.shape[1], x.max()+9)
y0, y1 = max(0, y.min()-8), min(fixed_mask.shape[0], y.max()+9)
cropmask = fixed_mask[y0:y1, x0:x1]
vmax = max(.01, float(np.ceil(max(row['difference'][fixed_mask].max() for row in rows) / .005) * .005))
fig = plt.figure(figsize=(8.5, 11), dpi=180, facecolor='white')
fig.text(.07, .95, 'What does the locality metric measure?', fontsize=18, weight='bold')
fig.text(.07, .915, 'Original baseline 899/start8 · seed 0 · selected external view 1', fontsize=11)
fig.text(.07, .887, 'Diagnostic illustration; no action-accuracy or human-quality claim.', fontsize=10, color='#3c4c5b')
ax = fig.add_axes([.07, .60, .48, .26])
ax.imshow(initial); ax.contour(fixed_mask, levels=[.5], colors=['lime'], linewidths=1)
ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='cyan', linewidth=.9))
ax.set_title('Recorded initial input\nGreen: fixed mask; cyan: display crop', fontsize=10)
ax.set_axis_off()
ax = fig.add_axes([.63, .60, .29, .26])
ax.imshow(initial[y0:y1, x0:x1], interpolation='nearest')
ax.contour(cropmask, levels=[.5], colors=['lime'], linewidths=1)
ax.set_title('Input-only mask crop\n8-pixel context margin', fontsize=10)
ax.set_axis_off()
fig.text(.07, .55, 'Future-mean branch RGB difference inside the fixed mask', fontsize=13, weight='bold')
fig.text(.07, .523, 'Each pixel averages |A − B| over RGB channels and future slots 1–4.', fontsize=10)
cmap = plt.get_cmap('magma').copy(); cmap.set_bad('#c9cdd1')
for i, row in enumerate(rows):
    ax = fig.add_axes([.07+i*.30, .31, .255, .18])
    values = np.ma.array(row['difference'][y0:y1, x0:x1], mask=~cropmask)
    im = ax.imshow(values, vmin=0, vmax=vmax, cmap=cmap, interpolation='nearest')
    ax.set_title(row['label'], fontsize=10)
    ax.set_xlabel(f"Mask mean {row['mask_mean']:.6f}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    row['pixels_above_color_scale'] = int((row['difference'][fixed_mask] > vmax).sum())
cax = fig.add_axes([.20, .257, .60, .018])
fig.colorbar(im, cax=cax, orientation='horizontal', ticks=np.linspace(0, vmax, 5))
cax.set_xlabel(f'Mean absolute RGB01 difference: common scale 0 to {vmax:g}', fontsize=10)
notes = [
    'Gray pixels are outside the fixed mask and are excluded from the reported mean. The crop is determined only by the frozen input mask, not by generated outcomes.',
    'A = recorded-pose replay; B = initial-pose hold. The two branches have different actions, so equality is only a background-locality objective, not a universal visual target.',
    'The paired method has higher mask disagreement in this illustrative baseline example. One example explains the score; the full campaign table supplies aggregate evidence.',
    'Displayed maps are derived differences, not photographic frames. Generated frames in the full atlas remain unmarked. Source arrays and metadata hashes accompany this figure.'
]
ypos=.185
for note in notes:
    lines=textwrap.wrap(note, width=113)
    fig.text(.07, ypos, '\n'.join(lines), fontsize=8.6, va='top', linespacing=1.35)
    ypos -= .018*len(lines)+.013
fig.savefig(OUT / 'locality_diagnostic.png', dpi=180)
fig.savefig(OUT / 'locality_diagnostic.pdf')
plt.close(fig)
for row in rows: del row['difference']
record = {'kind':'saved_array_locality_measurement_illustration','case_id':CASE,'seed':SEED,'view':VIEW,
          'selection':'Outcome-aware illustrative selection after baseline results; the baseline cohort was prespecified, while this diagnostic was chosen later. Display crop uses the frozen input mask only.',
          'crop_xyxy':[int(x0),int(y0),int(x1),int(y1)],'crop_context_pixels':8,'mask_pixels':int(fixed_mask.sum()),
          'difference_definition':'mean over future slots1-4 and RGB channels of abs(branch_a-branch_b), followed by mean over the fixed mask',
          'color_scale_rgb01':[0,vmax],'scale_rule':'Common masked maximum rounded upward to nearest0.005 RGB01; no clipping','outside_mask_display':'gray, excluded from score',
          'source_rows':rows,'human_output_review':False,'action_accuracy_claim':False,
          'builder_sha256':sha(__file__),
          'artifacts':[{'path':p.name,'sha256':sha(p)} for p in [OUT/'locality_diagnostic.png',OUT/'locality_diagnostic.pdf']]}
(OUT/'locality_diagnostic.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({'mask_means':{x['method']:x['mask_mean'] for x in rows},'pixels_clipped':[x['pixels_above_color_scale'] for x in rows]},indent=2))
