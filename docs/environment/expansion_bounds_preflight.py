import hashlib,json,tempfile,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from causal_guidance.data.pilot_inputs import prepare_extended_inputs
ROOT=Path('/home/shig/CS689Zhengzhong')
STAT=ROOT/'third_party/Ctrl-World/dataset_meta_info/droid/stat.json'
stat=json.loads(STAT.read_text())
normalizer=lambda value,low,high: np.clip(2*(value-low)/(high-low+1e-8),0,2)-1
# The expression below matches the native arithmetic order exactly.
def normalize(value,low,high):
    return np.clip(2*(value-low)/(high-low+1e-8)-1,-1,1)
def encode(rgb):
    assert tuple(rgb.shape)==(1,3,192,320) and rgb.device.type=='cpu'
    return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda generator: torch.randn((1,4,24,40),generator=generator)))
agent=SimpleNamespace(state_p01=np.array(stat['state_01'])[None,:],state_p99=np.array(stat['state_99'])[None,:],device='cpu',dtype=torch.float32,normalize_bound=normalize,model=SimpleNamespace(pipeline=SimpleNamespace(vae=SimpleNamespace(encode=encode,config=SimpleNamespace(scaling_factor=.18215)))))
start=time.perf_counter(); outcomes=[]
with tempfile.TemporaryDirectory() as temp:
    for cohort in ['annotations/expanded_review/cohort.json','annotations/exploratory_initials/cohort.json']:
        for case in json.loads((ROOT/cohort).read_text())['cases']:
            folder=Path(temp)/case['case_id']
            result=prepare_extended_inputs(agent,case,0,folder,ROOT)
            arrays=result['arrays']
            assert result['condition'].shape==(1,4,72,40)
            assert result['history'].shape==(1,6,4,72,40)
            assert result['noise'].shape==(1,5,4,72,40)
            for name,declared in [('replay','normalized_a'),('hold','normalized_b')]:
                np.testing.assert_allclose(arrays[name+'_effective_poses'][6:],case['action_pair'][declared],atol=0,rtol=0)
            eligible=case['factual_reference_validated']
            assert ('factual_reference' in arrays)==eligible
            assert ('reference_original_uint8' in arrays)==eligible
            with np.load(folder/'inputs.npz') as cached:
                for key in arrays:
                    np.testing.assert_array_equal(cached[key],arrays[key])
            outcomes.append({'case_id':case['case_id'],'source_role':case['source_role'],'factual_reference_validated':eligible,'status':'passed','exact_declared_actions':True,'cache_round_trip_exact':True,'frame_indices':arrays['frame_indices'].tolist()})
            print(case['case_id'],'passed',flush=True)
hash_file=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
report={'status':'passed','evidence_type':'CPU input/encoding-wrapper preflight with synthetic VAE latents, no model inference','bounds_shape':[1,7],'bounds_path':str(STAT.relative_to(ROOT)),'bounds_sha256':hash_file(STAT),'adapter_sha256':hash_file(ROOT/'src/causal_guidance/data/pilot_inputs.py'),'case_count':len(outcomes),'duration_seconds':time.perf_counter()-start,'cases':outcomes,'command':'PYTHONPATH=src /scratch/user/shig/cs689_causal_guidance/env/bin/python /tmp/expansion_bounds_preflight.py','script_sha256':hash_file(Path(__file__))}
(ROOT/'docs/environment/expansion_bounds_preflight.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2),flush=True)
