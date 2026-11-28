import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC=importlib.util.spec_from_file_location('pilot_crosscheck',Path(__file__).resolve().parents[2]/'scripts/crosscheck_pilot_metrics.py')
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)


def arrays():
    mask=np.zeros((16,20),dtype=np.uint8);mask[:8]=1
    return {'generated_a':np.full((3,5,3,16,20),.4),
        'generated_b':np.full((3,5,3,16,20),.6),
        'initial':np.full((3,3,16,20),.2),'mask':mask,
        'factual_reference':np.full((3,5,3,16,20),.5)}


def test_independent_constant_metrics_and_ssim_have_analytic_values():
    actual=MODULE.recompute(arrays(),1,True)
    assert actual['background_drift_mean']==pytest.approx(.3)
    assert actual['pair_background_difference']==pytest.approx(.2)
    assert actual['outside_mask_temporal_a']==0
    assert actual['factual_replay_mse']==pytest.approx(.01)
    assert actual['factual_replay_psnr_db']==pytest.approx(20)
    assert actual['factual_replay_ssim']==pytest.approx((2*.4*.5+.0001)/(.4**2+.5**2+.0001),abs=1e-11)


def test_independent_metrics_exclude_initial_output_slot():
    saved=arrays();before=MODULE.recompute(saved,0,True)
    saved['generated_a'][:,0]=1;saved['generated_b'][:,0]=0;saved['factual_reference'][:,0]=1
    assert MODULE.recompute(saved,0,True)==before


def test_snapshot_reference_injection_is_rejected_and_quality_stays_unknown():
    saved=arrays()
    with pytest.raises(ValueError,match='Unvalidated snapshot'):MODULE.recompute(saved,0,False)
    del saved['factual_reference']
    actual=MODULE.recompute(saved,0,False)
    assert all(actual[key] is None for key in ('factual_replay_mse','factual_replay_psnr_db','factual_replay_ssim','recorded_outside_mask_change'))
    with pytest.raises(ValueError,match='Validated reference is missing'):MODULE.recompute(saved,0,True)


def test_metric_comparison_enforces_tolerance_and_unknown_values():
    assert MODULE.compare_value(1.,1.+1e-13,'background_drift_mean')<1e-12
    with pytest.raises(ValueError,match='exceeds'):MODULE.compare_value(1.,1.+1e-8,'background_drift_mean')
    with pytest.raises(ValueError,match='Unavailable-value mismatch'):MODULE.compare_value(None,0.,'factual_replay_ssim')
