#!/usr/bin/env python3
"""CPU-only native tensor spatial-energy accounting; no model/decoder calls."""
from pathlib import Path
import datetime,hashlib,json,math,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/'results/milestone2/precision_diagnostic_20261128_761e6b2ea535fa0ea477'
PIN_RUN='6d897f32b2a5df9c17ea6289bd608f054c417fae69975de84df60a21345dd2c5'
PIN_GEOMETRY='7283faf0501e54ba0a5efee5a76783b8280032fd4e5212df11d0b1d578d15637'
PIN_PAIRED='c00fa3cc2df5d532b971e12c4165afbaa726f1e4289057fd6f0335cdb7ec4e82'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())

def main():
 output=HERE/'camera_band_shares.json';note=HERE/'camera_band_shares.md'
 assert not output.exists() and not note.exists(),'Refuse overwrite'
 inputs={};counts={'native_files':0,'native_tensor_fingerprints':0,'band_layout_crosschecks':0,'squared_energy_crosschecks':0}
 def pin(p,expected):
  digest=sha(p);assert digest==expected,str(p);inputs[p.relative_to(ROOT).as_posix()]=digest
 pin(RUN/'run.json',PIN_RUN);run=read(RUN/'run.json')
 pin(HERE/'saved_gradient_geometry.json',PIN_GEOMETRY);geometry=read(HERE/'saved_gradient_geometry.json')
 pin(ROOT/'src/causal_guidance/sampling/paired.py',PIN_PAIRED)
 archive=read(ROOT/'artifacts/CS689Zhengzhong_further_study_20261128.json')
 assert archive['archive_sha256']=='e5b13129fb5d086731343f77a72f6e2b0341a6a7b16219d3ac92298e02bedaf0'
 archived={x['path']:x['sha256'] for x in archive['files']}
 assert archived['src/causal_guidance/sampling/paired.py']==PIN_PAIRED
 print('Pinned geometry, native precision record and archived packed-view layout.',flush=True)
 import torch
 torch.set_num_threads(2)
 sys.path.insert(0,str(ROOT/'src'))
 from causal_guidance.sampling.paired import unpack_views
 assert Path(unpack_views.__code__.co_filename).resolve()==(ROOT/'src/causal_guidance/sampling/paired.py').resolve()
 def load(p,entry):
  pin(p,entry['sha256']);values=torch.load(p,map_location='cpu',weights_only=True)
  assert set(values)==set(entry['tensors'])
  for k,v in values.items():
   v=v.detach().cpu().contiguous();meta=entry['tensors'][k]
   digest=hashlib.sha256(str(v.shape).encode()+str(v.dtype).encode()+v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
   assert digest==meta['sha256'] and list(v.shape)==meta['shape'] and str(v.dtype)==meta['dtype'] and v.numel()==meta['elements']
   assert bool(torch.isfinite(v).all());counts['native_tensor_fingerprints']+=1
  counts['native_files']+=1
  return values
 def shares(v):
  assert tuple(v.shape)==(1,5,4,72,40)
  bands=unpack_views(v).double();a=v.double().numpy()
  independent=np.stack([a[0,:,:,24*i:24*(i+1),:] for i in range(3)])
  assert np.array_equal(bands.numpy(),independent);counts['band_layout_crosschecks']+=1
  energies=[float(x.square().sum()) for x in bands]
  independent_energy=[float(np.sum(independent[i]**2,dtype=np.float64)) for i in range(3)]
  for x,y in zip(energies,independent_energy):
   assert math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-25);counts['squared_energy_crosschecks']+=1
  total=float(v.double().square().sum());assert math.isclose(sum(energies),total,rel_tol=1e-12,abs_tol=1e-25)
  assert total>0
  nz=[int(torch.count_nonzero(x)) for x in bands]
  return {'squared_l2_total':total,'squared_l2_per_view':energies,'squared_l2_share_per_view':[x/total for x in energies],
   'selected_view1_squared_l2_share':energies[1]/total,'outside_selected_view_squared_l2_share':(energies[0]+energies[2])/total,
   'nonzero_entries_per_view':nz,'entries_per_view':bands[0].numel(),'outside_selected_view_exactly_zero':nz[0]==nz[2]==0}
 gradient_rows=[];gradient_cosines=[]
 def cosine(a,b):
  a,b=a.double(),b.double();return float((a*b).sum()/(a.norm()*b.norm()))
 for branch in (0,1):
  for objective in ('anchor','combined'):
   entry=run['branches'][str(branch)]['denoiser'][objective]['artifact'];terms=load(RUN/entry['path'],entry)
   metrics={}
   for name in ('clean_gradient','direct_gradient','model_gradient','latent_gradient'):
    metrics[name]=shares(terms[name]);gradient_rows.append({'branch':branch,'objective':objective,'component':name,**metrics[name]})
   assert metrics['clean_gradient']['outside_selected_view_exactly_zero'] and metrics['direct_gradient']['outside_selected_view_exactly_zero']
   d,g=terms['direct_gradient'],terms['latent_gradient']
   whole=cosine(d,g);within=cosine(unpack_views(d)[1],unpack_views(g)[1])
   identity=within*math.sqrt(metrics['latent_gradient']['selected_view1_squared_l2_share'])
   assert math.isclose(whole,identity,rel_tol=1e-12,abs_tol=1e-14)
   gradient_cosines.append({'branch':branch,'objective':objective,'direct_full_whole_cosine':whole,
    'direct_full_selected_view1_cosine':within,'selected_only_direct_cosine_identity_value':identity,
    'identity':'whole cosine = selected-view cosine * sqrt(full selected-view squared-L2 share), because direct is exactly zero in the other views'})
 artifact=geometry['stored_tensors'];clones=load(HERE/artifact['path'],artifact);update_rows=[];update_metrics={}
 for s in geometry['clone_steps']:
  value=clones[s['delta_tensor']];m=shares(value)
  if s['mode']=='direct_nativecast':assert m['outside_selected_view_exactly_zero']
  row={k:s[k] for k in ('branch','objective','mode','step_size','delta_tensor')};row.update(m)
  update_rows.append(row);update_metrics[s['delta_tensor']]=m
 update_cosines=[]
 for b in (0,1):
  for objective in ('anchor','combined'):
   for strength in (.001,.00025):
    base=f'b{b}_{objective}_';suffix=f'_step{str(strength).replace(".","p")}_delta_fp32'
    fk=base+'full_computed'+suffix;dk=base+'direct_nativecast'+suffix;f,d=clones[fk],clones[dk]
    whole=cosine(f,d);within=cosine(unpack_views(f)[1],unpack_views(d)[1])
    identity=within*math.sqrt(update_metrics[fk]['selected_view1_squared_l2_share'])
    assert math.isclose(whole,identity,rel_tol=1e-12,abs_tol=1e-14)
    update_cosines.append({'branch':b,'objective':objective,'step_size':strength,'whole_update_cosine':whole,
      'selected_view1_update_cosine':within,'selected_only_direct_cosine_identity_value':identity})
 for p,d in inputs.items():assert sha(ROOT/p)==d,'Input changed'
 report={'status':'passed','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'date_local':'2026-11-29',
  'script_sha256':sha(Path(__file__)),'scope':'Retrospective per-camera spatial distribution of pinned saved gradients and CPU clone deltas, one case/seed/step.',
  'case_id':'official_899_start8','seed':0,'step':30,'selected_view':1,
  'layout':{'packed':[1,5,4,72,40],'unpacked':[3,5,4,24,40],'height_bands':[[0,24],[24,48],[48,72]],'band_end_exclusive':True,'included_temporal_slots':[0,1,2,3,4]},
  'definition':'Sum of squared FP64 tensor entries per camera band, divided by sum across all three camera bands; equal element counts per band.',
  'gradient_rows':gradient_rows,'gradient_cosine_factorizations':gradient_cosines,'realized_update_rows':update_rows,'update_cosine_factorizations':update_cosines,
  'counts':counts,'input_hashes':inputs,'all_inputs_unchanged':True,'source_archive_sha256':archive['archive_sha256'],
  'model_calls':0,'decoder_calls':0,'gpu_allocations':0,'solver_advances':0,'actual_new_losses':None,'holdout_consumed':False,
  'limits':['Squared-L2 shares describe spatial support and energy, not attention, causality, damage, or action correctness.',
   'Latent-camera bands are not image masks; energy shares are not pixel-edit shares.',
   'The full derivative is computed at native precision, not verified higher-precision ground truth.',
   'Zero direct latent updates outside view1 do not guarantee unchanged future model outputs in other views.',
   'Whole and selected-view cosines factor algebraically; this does not locate a numerical fault.',
   'All five latent temporal slots are included because temporal decoder differentiation can reach slot0 despite future-only loss.',
   'No GPU outcome from the planned response study is used in this analysis.']}
 output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 lines=['# Camera-band shares in saved gradients and updates','',report['scope'],'',
 'The selected camera is view 1. Each number below is the fraction of squared latent L2 magnitude in that camera band; the other two bands contain the remainder. All five latent temporal slots are included. These are spatial distributions, not image-damage, attention, or causality measurements.','',
 '| Branch | Objective | Direct selected-view share | Full selected-view share | Model selected-view share | Direct/full selected-view cosine |','|---|---|---:|---:|---:|---:|']
 for row in gradient_cosines:
  b,o=row['branch'],row['objective'];match={x['component']:x for x in gradient_rows if x['branch']==b and x['objective']==o}
  lines.append(f"| {'replay' if b==0 else 'hold'} | {o} | {match['direct_gradient']['selected_view1_squared_l2_share']:.6f} | {match['latent_gradient']['selected_view1_squared_l2_share']:.6f} | {match['model_gradient']['selected_view1_squared_l2_share']:.6f} | {row['direct_full_selected_view1_cosine']:.6f} |")
 lines+=['','Both clean and direct gradients are exactly zero outside the selected camera. All eight direct-mode realized updates are likewise exactly zero outside that band. The full computed gradients and full-mode realized updates have nonzero entries in all three camera bands. No model forward was run here; the next denoiser evaluation can spread the effect of a localized latent update.','',
 '| Branch | Objective | Step | Full-update selected-view share | Direct-update selected-view share |','|---|---|---:|---:|---:|']
 for c in update_cosines:
  b,o,s=c['branch'],c['objective'],c['step_size'];match={x['mode']:x for x in update_rows if x['branch']==b and x['objective']==o and x['step_size']==s}
  lines.append(f"| {'replay' if b==0 else 'hold'} | {o} | {s:.5f} | {match['full_computed']['selected_view1_squared_l2_share']:.6f} | {match['direct_nativecast']['selected_view1_squared_l2_share']:.6f} |")
 lines+=['','Because direct tensors have support only in view 1, the whole-tensor cosine equals the within-view-1 cosine times the square root of the full tensor\'s view-1 squared-L2 share. This identity was checked independently for gradients and realized deltas. It is an accounting identity, not proof of why the model responds as it does.','',
 'See [camera_band_shares.json](camera_band_shares.json) for all three bands, nonzero counts, cosine factorizations, native input hashes and numerical cross-checks. The earlier geometry artifacts are unchanged.']
 note.write_text('\n'.join(lines)+'\n')
 print(json.dumps({'status':'passed','counts':counts,'gradient_cosines':gradient_cosines,'full_gradient_shares':[r for r in gradient_rows if r['component']=='latent_gradient']},indent=2),flush=True)
if __name__=='__main__':main()
