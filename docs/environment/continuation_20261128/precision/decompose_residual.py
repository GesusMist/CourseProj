"""Independent saved-tensor FP64 residual bookkeeping; no model/kernel attribution."""
import hashlib,json,pathlib
import numpy as np
import torch
torch.set_num_threads(1)
r=pathlib.Path('/home/shig/CS689Zhengzhong/results/milestone2/guidance_diagnostic_strict_retry_20261128_1db5cd58472334106183')
record=json.loads((r/'run.json').read_text());checks=[];problems=[];files={}
def check(value,name):
 checks.append(name)
 if not value:problems.append(name)
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def array(t):return t.detach().cpu().double().numpy()
def norm(x):return float(np.linalg.norm(x.ravel()))
def cosine(x,y):
 d=norm(x)*norm(y)
 return float(np.sum(x*y))/d if d else None
def load(meta):
 name=meta['path'];check(sha(r/name)==meta['sha256'],'artifact checksum '+name);files[name]=meta['sha256']
 tensors=torch.load(r/name,map_location='cpu',weights_only=True)
 for key,t in tensors.items():
  digest=hashlib.sha256(str(t.shape).encode()+str(t.dtype).encode()+t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
  check(digest==meta['tensors'][key]['sha256'],'native tensor checksum '+name+'/'+key)
 return {k:array(t) for k,t in tensors.items()}
rows={}
for branch,result in record['branches'].items():
 terms={'combined':load(result['denoiser_repeats'][0]),'anchor':load(result['objective_gradients']['anchor']),'pair':load(result['objective_gradients']['pair'])}
 direct={k:v['direct_gradient'] for k,v in terms.items()};model={k:v['model_gradient'] for k,v in terms.items()};latent={k:v['latent_gradient'] for k,v in terms.items()}
 residual=lambda x:x['combined']-x['anchor']-x['pair']
 pieces={'direct_path':residual(direct),'model_path':residual(model),'final_add_rounding':residual({k:latent[k]-direct[k]-model[k] for k in terms})}
 total=residual(latent);summed=pieces['direct_path']+pieces['model_path']+pieces['final_add_rounding']
 check(np.array_equal(summed,total),'exact FP64 residual reconstruction branch'+branch)
 cot={k:load(result['cotangents'][k])['view1'] for k in terms};clean={k:terms[k]['clean_gradient'] if k!='combined' else load(result['decoder_repeats'][0])['clean_gradient'] for k in terms}
 cotres=residual(cot);cleanres=residual(clean);reference=latent['anchor']+latent['pair'];scale=norm(reference);totalnorm=norm(total)
 rows[branch]={'latent_total_residual_l2':totalnorm,'reference_sum_latent_l2':scale,'relative_latent_residual_l2':totalnorm/scale if scale else None,
  'components':{k:{'l2':norm(v),'ratio_to_total_residual_norm':norm(v)/totalnorm if totalnorm else None,'cosine_with_total_residual':cosine(v,total)} for k,v in pieces.items()},
  'direct_model_residual_cosine':cosine(pieces['direct_path'],pieces['model_path']),
  'exact_component_sum':bool(np.array_equal(summed,total)),
  'image_cotangent_residual':{'exact_zero':bool(np.all(cotres==0)),'l2':norm(cotres),'max_abs':float(np.max(np.abs(cotres)))},
  'clean_gradient_residual':{'l2':norm(cleanres),'relative_l2':norm(cleanres)/norm(clean['anchor']+clean['pair'])},
  'per_objective_cancellation':{k:{'direct_l2':norm(direct[k]),'model_l2':norm(model[k]),'latent_l2':norm(latent[k]),'direct_model_cosine':cosine(direct[k],model[k]),'sum_component_norms_over_result':(norm(direct[k])+norm(model[k]))/norm(latent[k]),'final_add_rounding_l2':norm(latent[k]-direct[k]-model[k])} for k in terms}}
output={'status':'passed' if not problems else 'failed','run_id':r.name,'run_sha256':sha(r/'run.json'),'script_sha256':sha(__file__),'checks':len(checks),'problems':problems,'files':files,'branches':rows,'interpretation':'Exact bookkeeping on stored BF16 terms, evaluated in FP64. Component norm ratios need not sum to one and are not causal fractions explained. Direct/model cancellation can amplify component errors. This does not identify a kernel, isolate precision causes, validate a proposed fix, or establish video/action efficacy.'}
p=pathlib.Path('/tmp/cs689_strict_residual_decomposition_20261128.json');p.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps({k:v for k,v in output.items() if k!='files'},indent=2))
if problems:raise SystemExit(1)
