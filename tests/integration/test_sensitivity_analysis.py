"""Synthetic-only checks for paired strength matching and independent unit counts."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import analyze_sensitivity as sensitivity
from evaluate_pilot import MATCH_FIELDS, METRICS


def campaign(strength,case_seeds=(('case_a','scene_a',0),('case_b','scene_b',0),('case_c','scene_c',0))):
    rows=[]
    for case,scene,seed in case_seeds:
        for method in sensitivity.GUIDED_METHODS:
            rows.append({'case_id':case,'scene_id':scene,'seed':seed,'method':method,'selected_view':0,
                'analysis_status':'valid','matched_inputs':{k:'a'*64 for k in MATCH_FIELDS},
                **{metric:1. for metric in METRICS}})
    run={'run_id':str(strength),'config':{'guidance':{'step_size':strength,'trust_ratio':.001,
        'guidance_steps':[30,40,45],'anchor_weight':1.,'pair_weight':1.,'gradient_mode':'exact_current_step'}},
        **{key:'synthetic_test_only' for key in sensitivity.MODEL_FIELDS}}
    run['scheduler_config']={'prediction_type':'v_prediction','_use_default_values':['alpha','beta']}
    run['config']['methods']=list(sensitivity.GUIDED_METHODS)
    run['pairs']=[f"{r['case_id']}_{r['seed']}_{r['method']}" for r in rows]
    return {'run':run,'analysis':{'rows':rows},'core_hashes':{name:'a'*64 for name in sensitivity.CORE_FILES},
            'sigmas':list(range(50,-1,-1))}


class StrengthMatching(unittest.TestCase):
    def test_same_setting_repeat_requires_original_guidance_and_method_order(self):
        baseline,repeat=campaign(.001),campaign(.001)
        repeat['run']['run_id']='synthetic_repeat'
        self.assertEqual(len(sensitivity.match_campaigns(baseline,repeat,varied_setting=None)),6)
        repeat['run']['config']['guidance']['step_size']=.0005
        with self.assertRaisesRegex(ValueError,'Same-setting repeat'):
            sensitivity.match_campaigns(baseline,repeat,varied_setting=None)
        repeat=campaign(.001);repeat['run']['config']['methods'].reverse()
        with self.assertRaisesRegex(ValueError,'execution order'):
            sensitivity.match_campaigns(baseline,repeat,varied_setting=None)

    def test_schedule_ablation_whitelists_only_guidance_steps(self):
        baseline,variant=campaign(.001),campaign(.001)
        variant['run']['config']['guidance']['guidance_steps']=[30,40]
        self.assertEqual(len(sensitivity.match_campaigns(baseline,variant,varied_setting='guidance_steps')),6)
        variant['run']['config']['guidance']['trust_ratio']=.0005
        with self.assertRaisesRegex(ValueError,'more than guidance_steps'):
            sensitivity.match_campaigns(baseline,variant,varied_setting='guidance_steps')

    def test_gradient_comparison_reports_exact_tolerant_and_divergent_arrays(self):
        original=np.full((2,3),1e-6,dtype=np.float64)
        exact=sensitivity.compare_gradient_arrays(original,original.copy())
        self.assertTrue(exact['exactly_equal']);self.assertEqual(exact['maximum_absolute_difference'],0)
        small=original.copy();small[0,0]+=1e-11
        tolerant=sensitivity.compare_gradient_arrays(original,small)
        self.assertFalse(tolerant['exactly_equal']);self.assertTrue(tolerant['within_tolerance'])
        changed=original.copy();changed[0,0]+=1e-5
        self.assertFalse(sensitivity.compare_gradient_arrays(original,changed)['within_tolerance'])

    def test_gradient_evidence_nonfinite_or_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):sensitivity.compare_gradient_arrays(np.ones(3),np.ones(4))
        with self.assertRaises(ValueError):sensitivity.compare_gradient_arrays(np.ones(3),np.array([1.,np.nan,1.]))

    def test_same_inputs_and_core_allow_analysis_only_source_digest_change(self):
        baseline,variant=campaign(.001),campaign(.0005)
        baseline['run']['source_digest']='a'*64;variant['run']['source_digest']='b'*64
        for row in variant['analysis']['rows']:row['background_drift_mean']+=.2
        rows=sensitivity.match_strength(baseline,variant)
        self.assertEqual(len(rows),6)
        self.assertEqual(len({(r['case_id'],r['seed']) for r in rows}),3)
        self.assertTrue(all(abs(r['background_drift_mean']-.2)<1e-12 for r in rows))
        self.assertTrue(all(r['baseline_campaign_id']!=r['variant_campaign_id'] for r in rows))

    def test_non_step_guidance_changes_cannot_masquerade_as_strength(self):
        for field,value in [('trust_ratio',.0005),('guidance_steps',[30,40]),('pair_weight',.5)]:
            with self.subTest(field=field):
                baseline,variant=campaign(.001),campaign(.0005)
                variant['run']['config']['guidance'][field]=value
                with self.assertRaisesRegex(ValueError,'non-step guidance'):
                    sensitivity.match_strength(baseline,variant)

    def test_changed_core_model_noise_camera_or_timing_are_rejected(self):
        for kind in ('core','model','noise','camera','fps','sigmas'):
            with self.subTest(kind=kind):
                baseline,variant=campaign(.001),campaign(.0005)
                if kind=='core':variant['core_hashes'][sensitivity.CORE_FILES[0]]='b'*64
                elif kind=='model':variant['run']['frozen_state_sha256']='changed'
                elif kind=='noise':variant['analysis']['rows'][0]['matched_inputs']['noise_sha256']='b'*64
                elif kind=='camera':variant['analysis']['rows'][0]['selected_view']=1
                elif kind=='sigmas':variant['sigmas'][30]+=.1
                else:variant['analysis']['rows'][0]['nominal_source_fps']=4.
                with self.assertRaises(ValueError):sensitivity.match_strength(baseline,variant)

    def test_only_scheduler_default_name_order_is_ignored(self):
        baseline,variant=campaign(.001),campaign(.0005)
        variant['run']['scheduler_config']['_use_default_values']=['beta','alpha']
        self.assertEqual(len(sensitivity.match_strength(baseline,variant)),6)
        variant['run']['scheduler_config']['prediction_type']='epsilon'
        with self.assertRaisesRegex(ValueError,'scheduler_config'):
            sensitivity.match_strength(baseline,variant)

    def test_duplicates_missing_methods_and_invalid_attempts_do_not_inflate_units(self):
        for kind in ('duplicate','missing','failed'):
            with self.subTest(kind=kind):
                baseline,variant=campaign(.001),campaign(.0005)
                if kind=='duplicate':variant['analysis']['rows'].append(copy.deepcopy(variant['analysis']['rows'][0]))
                elif kind=='missing':variant['analysis']['rows'].pop()
                else:variant['analysis']['rows'][0]['analysis_status']='failed_or_incomplete'
                with self.assertRaises(ValueError):sensitivity.match_strength(baseline,variant)

    def test_identical_strength_requires_separate_replication_analysis(self):
        with self.assertRaisesRegex(ValueError,'replication'):
            sensitivity.match_strength(campaign(.001),campaign(.001))

    def test_strength_changes_equal_weight_scene_labels_not_repeated_seeds(self):
        cases=[('case_a','scene_a',seed) for seed in range(5)]+[('case_b','scene_b',0)]
        baseline,variant=campaign(.001,cases),campaign(.0005,cases)
        for row in variant['analysis']['rows']:
            row['background_drift_mean']+=1 if row['scene_id']=='scene_a' else 5
        scene_rows,summary=sensitivity.summarize_changes(sensitivity.match_strength(baseline,variant))
        result=summary['0.0005']['M2']['background_drift_mean']
        self.assertEqual(result['mean'],3.)
        self.assertEqual(result['n'],2)
        self.assertIsNone(result['descriptive_declared_scene_bootstrap_95_percent'])
        self.assertEqual(len(scene_rows),4)

    def test_descriptive_bootstrap_is_reproducible_and_keeps_three_scene_units(self):
        baseline,variant=campaign(.001),campaign(.00025)
        for i,row in enumerate(variant['analysis']['rows']):row['background_drift_mean']+=i*.1
        rows=sensitivity.match_strength(baseline,variant)
        a=sensitivity.summarize_changes(rows,analysis_seed=7)
        b=sensitivity.summarize_changes(rows,analysis_seed=7)
        self.assertEqual(a,b)
        self.assertEqual(a[1]['0.00025']['M2']['background_drift_mean']['n'],3)


if __name__=='__main__':unittest.main()
