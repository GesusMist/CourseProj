import copy
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import campaign_summary_table as table


def rows():
    result=[]
    # Two windows share a declared setup; scene weights must not become window weights.
    for case,scene,seed,delta in [('a','shared',0,1.),('a','shared',1,-.5),('b','shared',0,3.),('c','other',0,-2.)]:
        for method,value in [('B_anchor',4.),('M2',4.+delta)]:
            result.append({'case_id':case,'scene_id':scene,'seed':seed,'method':method,
                'selected_view':0,'matched_inputs':{'noise':case+str(seed)},'analysis_status':'valid',
                **{metric:value for metric in table.METRICS}})
    return result


def test_campaign_directions_preserve_case_seed_and_shared_scene_denominators():
    result=table.summarize_campaign_rows(rows())
    assert result['case_seed_units']==4 and result['case_windows']==3 and result['declared_scene_labels']==2
    assert result['contrast_scene_equal_weight']['background_drift_mean']==pytest.approx(((1-.5+3)/3-2)/2)
    counts=result['direction_counts']['background_drift_mean']
    assert counts['case_seed_units']=={'n':4,'positive':2,'zero':0,'negative':2}
    assert counts['case_means']=={'n':3,'positive':2,'zero':0,'negative':1}
    assert counts['declared_scene_means']=={'n':2,'positive':1,'zero':0,'negative':1}


def test_campaign_summary_refuses_duplicate_or_unmatched_pairs():
    data=rows()
    with pytest.raises(ValueError,match='duplicate'):table.summarize_campaign_rows(data+[data[0]])
    changed=copy.deepcopy(data);changed[1]['matched_inputs']={'noise':'different'}
    with pytest.raises(ValueError,match='inputs or camera differ'):table.summarize_campaign_rows(changed)
    with pytest.raises(ValueError,match='missing a paired'):table.summarize_campaign_rows(data[:-1])


def test_registry_rejects_duplicate_run_before_artifact_loading(tmp_path):
    import json
    manifest=tmp_path/'registry.json'
    manifest.write_text(json.dumps({'campaigns':[{'campaign_id':'first','run_path':'same'}, {'campaign_id':'second','run_path':'same'}]}))
    with pytest.raises(ValueError,match='repeats an ID or executed run'):table.build(manifest,tmp_path/'out')
