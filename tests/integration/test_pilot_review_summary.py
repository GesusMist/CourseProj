from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from summarize_pilot_review import matched_source_contract


def test_legacy_review_contract_keeps_recorded_scope():
    contract=matched_source_contract({}, {}, {'reviewer_type':'assistant_visual_inspection'})
    assert contract['factual_reference_validated'] is True
    assert contract['source_role']=='legacy_recorded_validation'


def test_snapshot_review_cannot_change_source_eligibility_or_action_labels():
    source={'factual_reference_validated':False,'source_role':'official_new_setup_initial_snapshot',
        'action_family':'opposite_native_x','branch_labels':{'a':'Positive x','b':'Negative x'},
        'translation_magnitude_m':.03,'input_reviewer_type':'assistant'}
    assert matched_source_contract(source,source,source)['factual_reference_validated'] is False
    changed={**source,'branch_labels':{'a':'Replay','b':'Hold'}}
    with pytest.raises(ValueError,match='semantics changed'):matched_source_contract(source,source,changed)
    with pytest.raises(ValueError):matched_source_contract(source,source,{**source,'factual_reference_validated':True})
