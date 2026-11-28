"""Synthetic-only checks for repeat output differences and paired denominators."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import compare_campaigns as comparison


def images():
    mask=np.zeros((12,14),bool);mask[:,:7]=True
    return {'generated_a':np.zeros((3,5,3,12,14),np.float32),
        'generated_b':np.zeros((3,5,3,12,14),np.float32),
        'initial':np.zeros((3,3,12,14),np.float32),'mask':mask}


class CampaignOutputComparison(unittest.TestCase):
    def test_current_slot_excluded_from_video_metrics_but_full_tensor_exactness_is_reported(self):
        baseline=images();repeat=copy.deepcopy(baseline)
        repeat['generated_a'][:,0]=1.
        rows=comparison.decoded_differences(baseline,repeat,view=1)
        self.assertEqual(rows[0]['future_mae'],0)
        self.assertFalse(rows[0]['generated_all_slots_all_views_exact'])
        self.assertTrue(rows[0]['future_selected_view_exact'])
        repeat['generated_a'][1,2]=.25
        rows=comparison.decoded_differences(baseline,repeat,view=1)
        self.assertEqual(rows[0]['future_mae'],.0625)
        self.assertEqual(rows[0]['mask_mae'],.0625)
        self.assertAlmostEqual(rows[0]['all_views_future_mae'],.25/12)
        self.assertEqual(rows[1]['future_mae'],0)

    def test_observed_input_or_mask_change_refuses_repeat_comparison(self):
        for field in ('initial','mask'):
            with self.subTest(field=field):
                baseline=images();repeat=copy.deepcopy(baseline)
                repeat[field].flat[0]=1-repeat[field].flat[0]
                with self.assertRaisesRegex(ValueError,'different observed input or mask'):
                    comparison.decoded_differences(baseline,repeat,0)

    def test_branches_aggregate_to_pairs_then_equal_weight_scene_labels(self):
        rows=[]
        for case,scene,seed,value in [('a','scene_a',0,1.),('a','scene_a',1,1.),('b','scene_b',0,5.)]:
            for branch in ('a','b'):
                rows.append({'case_id':case,'scene_id':scene,'seed':seed,'method':'M2','branch':branch,
                    'generated_all_slots_all_views_exact':False,'latents_all_slots_all_views_exact':False,
                    **{metric:value for metric in comparison.DIFFERENCE_METRICS}})
        units,methods=comparison.summarize_output_differences(rows)
        self.assertEqual(len(units),3)
        self.assertEqual(methods['M2']['case_seed_pairs'],3)
        self.assertEqual(methods['M2']['branch_comparisons'],6)
        self.assertEqual(methods['M2']['scene_equal_weight_mean']['future_mae'],3.)
        with self.assertRaisesRegex(ValueError,'exactly two branches'):
            comparison.summarize_output_differences(rows[:-1])


if __name__=='__main__':unittest.main()
