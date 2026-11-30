#!/usr/bin/env python3
"""Build a self-contained offline editor from audited initial images only."""
from pathlib import Path
import base64
import hashlib
import json
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'artifacts/CS689Zhengzhong_background_region_editor_20261130.html'

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def rle(mask):
    flat = mask.reshape(-1).astype(np.uint8)
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(np.r_[0, edges, flat.size])
    return {'order': 'row-major-yx', 'start_value': int(flat[0]), 'counts': lengths.tolist()}

def main():
    inventory = json.loads((HERE / 'source_inventory.json').read_text())
    assert inventory['status'] == 'passed' and not inventory['problems']
    cases, tasks, assets = {}, [], {}
    for s in inventory['sources']:
        raw = (ROOT / s['image_path']).read_bytes()
        assert sha(raw) == s['image_sha256'], s['image_path']
        rgb = np.asarray(Image.open(ROOT / s['image_path']).convert('RGB'))
        assert rgb.shape == (192, 320, 3) and sha(rgb.tobytes()) == s['decoded_rgb_sha256']
        case_id, view = s['case_id'], s['view_index']
        assert view in (0, 1)
        task_id = f'{case_id}__view{view}'
        task = {
            'task_id': task_id, 'case_id': case_id, 'view_index': view,
            'image_sha256': s['image_sha256'], 'image_rgb_sha256': s['decoded_rgb_sha256'],
            'image_size_hw': [192, 320], 'source_frame_index': s['frame_index'],
            'source_kind': s['source_kind'], 'image_path': s['image_path'],
            'camera_name': f'exterior_{view+1}_left',
            'previous_mask': s['existing_mask'],
        }
        tasks.append(task)
        cases.setdefault(case_id, {
            'case_id': case_id, 'episode_id': s['episode_id'],
            'source_frame_index': s['frame_index'], 'source_kind': s['source_kind'],
            'priority_recent_study': s['priority_recent_study'],
            'source_group': s['source_group'], 'default_view_index': 0,
        })
        old = None
        if s['existing_mask']:
            mask_path = ROOT / s['existing_mask']['path']
            assert sha(mask_path.read_bytes()) == s['existing_mask']['sha256']
            mask = np.load(mask_path, allow_pickle=False)
            assert mask.shape == (192, 320) and np.all((mask == 0) | (mask == 1))
            old = rle(mask)
            cases[case_id]['default_view_index'] = view
        assets[task_id] = {'image': 'data:image/png;base64,' + base64.b64encode(raw).decode('ascii'), 'old_mask_rle': old}
    assert len(cases) == 15 and len(tasks) == 30
    catalog = {
        'kind': 'cs689_background_region_catalog', 'schema_version': 1,
        'annotation_purpose': 'post_output_exploratory_mask_proposal',
        'native_mask_size_hw': [192, 320],
        'source_inventory_sha256': sha((HERE/'source_inventory.json').read_bytes()),
        'source_cohort_hashes': inventory['source_cohort_hashes'],
        'cases': list(cases.values()), 'tasks': tasks,
    }
    catalog['pack_id'] = 'cs689_background_20261130_' + sha(json.dumps(catalog, sort_keys=True).encode())[:20]
    catalog_raw = (json.dumps(catalog, indent=2, ensure_ascii=True) + '\n').encode()
    (HERE / 'catalog.json').write_bytes(catalog_raw)
    pack = {'catalog': catalog, 'catalog_sha256': sha(catalog_raw), 'assets': assets}
    template = HERE / 'editor_template.html'
    if template.exists():
        source = template.read_text()
        assert source.count('__PACK_DATA__') == 1
        html = source.replace('__PACK_DATA__', json.dumps(pack, separators=(',', ':')).replace('<', '\\u003c'))
        OUT.write_text(html)
        (HERE/'build_manifest.json').write_text(json.dumps({
            'kind': 'offline_annotation_editor_build', 'pack_id': catalog['pack_id'],
            'catalog_sha256': sha(catalog_raw), 'case_count': 15, 'image_count': 30,
            'html_path': str(OUT.relative_to(ROOT)), 'html_sha256': sha(OUT.read_bytes()),
            'html_bytes': OUT.stat().st_size,
            'template_sha256': sha(template.read_bytes()), 'builder_sha256': sha(Path(__file__).read_bytes()),
            'historical_masks_changed': False, 'initial_human_labels_created': False,
        }, indent=2) + '\n')
        print(str(OUT), OUT.stat().st_size, sha(OUT.read_bytes()))
    print('catalog', catalog['pack_id'], sha(catalog_raw))

if __name__ == '__main__':
    main()
