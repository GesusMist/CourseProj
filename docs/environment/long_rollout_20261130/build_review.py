#!/usr/bin/env python3
"""Build a standalone offline review only from a passed native long-rollout audit.

No model/GPU calls; original MP4 bytes remain unchanged. Derived PNG patches and
SVG plots are explicitly labeled analysis displays. Refuses output overwrites.
"""
from pathlib import Path,PurePosixPath
import argparse,csv,datetime,hashlib,html,json,math,os,re,shutil,stat,time,zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
METHODS=('M0','B_anchor','M2')
LABELS={'M0':'No guidance','B_anchor':'Anchoring','M2':'Anchoring + pairing'}
COLORS={'M0':'#526273','B_anchor':'#147d92','M2':'#b55427'}
PREFIX='CS689_5second_review/'

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def require(value,message):
 if not value:raise RuntimeError(message)
def load_npz(p):
 with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def exact(a,b):return a.dtype==b.dtype and a.shape==b.shape and np.array_equal(a,b)
def relative_member(name):
 q=PurePosixPath(name);require(not q.is_absolute() and '..' not in q.parts and str(q)==name,'Unsafe relative path: '+name);return q

def make_plots(out,metrics,recorded):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 matplotlib.rcParams.update({'svg.fonttype':'none','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 seconds=np.arange(25)/5.;limit=max([max(recorded)]+[max(m['drift_'+b]) for m in metrics.values() for b in ('a','b')])*1.15
 limit=max(limit,.001)
 for family in ('mean','a','b'):
  fig,ax=plt.subplots(figsize=(10,3.5));fig.subplots_adjust(left=.10,right=.98,bottom=.19,top=.79)
  for t in (.8,1.6,2.4,3.2,4.0):ax.axvline(t,color='#ced5db',linewidth=.8,zorder=0)
  for method in METHODS:ax.plot(seconds,metrics[method]['drift_'+family],color=COLORS[method],linewidth=1.8,label=LABELS[method])
  ax.plot(seconds,recorded,color='#545454',linestyle='--',linewidth=1.6,label='Recorded replay context')
  ax.set(xlim=(0,4.8),ylim=(0,limit),xlabel='Nominal time (seconds)',ylabel='Masked RGB drift (0–1)')
  ax.set_xticks(np.arange(0,4.81,.8));ax.grid(axis='y',color='#edf0f3');ax.legend(loc='lower left',bbox_to_anchor=(0,1.03),ncol=2,frameon=False,fontsize=9)
  pos=ax.get_position();box={'x0':pos.x0,'x1':pos.x1,'y0':1-pos.y1,'y1':1-pos.y0}
  fig.savefig(out/'assets'/f'drift_{family}.svg',metadata={'Date':None,'Description':'Native-array background differences. Dashed recorded trace is replay context, not held-pose truth.'});plt.close(fig)
 return box

def make_mosaic(out,tiles,pin):
 from PIL import Image,ImageDraw,ImageFont
 import mediapy,imageio_ffmpeg
 font_path=Path('/usr/share/fonts/dejavu/DejaVuSans.ttf');pin(font_path)
 font=ImageFont.truetype(str(font_path),18);small=ImageFont.truetype(str(font_path),14)
 encoder=Path(imageio_ffmpeg.get_ffmpeg_exe());pin(encoder);mediapy.set_ffmpeg(str(encoder))
 frames=[];rectangles={}
 for t in range(25):
  canvas=Image.new('RGB',(1008,544),'#f4f7fa');draw=ImageDraw.Draw(canvas)
  draw.text((12,9),f'View 1 | All tiles are predictions | nominal t={t/5:.1f} s | 25 frames at 5 fps',font=font,fill='#162333')
  for col,method in enumerate(METHODS):
   x=12+332*col;draw.rectangle((x,40,x+319,43),fill=COLORS[method]);draw.text((x+3,46),LABELS[method],font=font,fill='#162333')
   for branch,y in [('a',88),('b',312)]:
    require(tiles[(method,branch)].shape==(25,192,320,3) and tiles[(method,branch)].dtype==np.uint8,'Unexpected mosaic tile source')
    canvas.paste(Image.fromarray(tiles[(method,branch)][t]),(x,y));rectangles[method+'_'+branch]=[x,y,x+320,y+192]
  draw.text((12,68),'Recorded actions: model predictions',font=small,fill='#243746')
  draw.text((12,292),'Held original pose: model predictions',font=small,fill='#243746')
  draw.text((12,510),'Derived display composite | six successive prediction chunks | one start and seed',font=small,fill='#526273')
  draw.text((12,527),'One tile per saved native time slot; original individual MP4s are included separately.',font=small,fill='#526273')
  frames.append(np.asarray(canvas).copy())
 video=np.stack(frames);target=out/'comparison_view1.mp4';mediapy.write_video(target,video,fps=5)
 decoded=mediapy.read_video(target);require(decoded.shape==video.shape and decoded.metadata.fps==5 and decoded.metadata.num_images==25,'Derived mosaic frame count/size/fps failed')
 Image.fromarray(video[0]).save(out/'assets/comparison_view1_poster.png')
 return {'path':'comparison_view1.mp4','sha256':sha(target),'bytes':target.stat().st_size,'kind':'derived_labeled_display_mosaic',
  'layout':'three method columns, two prediction-branch rows','method_columns':list(METHODS),'branch_rows':['replay_prediction','hold_prediction'],
  'tile_rectangles_xyxy':rectangles,'width':1008,'height':544,'frames':25,'fps':5,'container_duration_seconds':5,'nominal_first_last_span_seconds':4.8,
  'source':'Native generated_a/generated_b view1 float32 arrays, in original stitched temporal order.',
  'rgb_conversion':'(generated_float01 * 255).astype(uint8), same truncation used for original display encoding; no rescaling of tiles.',
  'temporal_interpolation':False,'temporal_repetition_added':False,'speed_change':False,'new_video_encoding':True,
  'assembled_uint8_frames_sha256':hashlib.sha256(video.tobytes()).hexdigest(),
  'source_tile_sha256':{m+'_'+b:hashlib.sha256(tiles[(m,b)].tobytes()).hexdigest() for m in METHODS for b in ('a','b')},
  'display_encode_mean_abs_uint8':float(np.abs(decoded.astype(np.int16)-video.astype(np.int16)).mean()),
  'encoder_file_sha256':sha(encoder),'font_file_sha256':sha(font_path),'mediapy_version':getattr(mediapy,'__version__','unavailable')}

def build(run_path,audit_path,output,archive_path):
 from PIL import Image
 started=time.monotonic();run_path=run_path.absolute();audit_path=audit_path.absolute();output=output.absolute();archive_path=archive_path.absolute()
 template_path=HERE/'review_template.html';protocol_path=HERE/'protocol.json';pins={}
 comparison_copy=ROOT/'artifacts/CS689Zhengzhong_5second_comparison_view1_20261130.mp4'
 def pin(p,expected=None):
  p=Path(p);digest=sha(p);require(expected is None or digest==expected,'Input hash mismatch: '+str(p));require(str(p) not in pins or pins[str(p)]==digest,'Previously pinned input changed: '+str(p));pins[str(p)]=digest;return digest
 for p in (output,archive_path,archive_path.with_suffix('.json'),archive_path.with_suffix('.zip.sha256'),archive_path.with_suffix('.zip.partial'),HERE/'review_build_verification.json',comparison_copy,comparison_copy.with_suffix('.json')):
  require(not p.exists() and not p.is_symlink(),'Refuse overwrite: '+str(p))
 run_sha=pin(run_path/'run.json');run=read(run_path/'run.json');audit_sha=pin(audit_path);audit=read(audit_path)
 require(run['status']=='completed' and run.get('finished_utc') and run['sources_unchanged'] and run['frozen_state_unchanged'] and run['holdout_consumed'] is False,'Native run is not terminal and preserved')
 require(audit['status']=='passed' and not audit['problems'] and audit['run_sha256']==run_sha and audit['run_id']==run_path.name,'Independent audit is missing, failed, or stale')
 require(audit['display_videos_decoded']==18 and audit['container_duration_checked'] and audit['frames_per_stitched_video']==25,'Independent audit must verify all18 videos and actual25-frame/5fps timing')
 require(len(audit['display_video_metadata'])==18 and all(x['fps']==5 and x['frames']==25 and x['duration_seconds']==5 for x in audit['display_video_metadata']),'Independent video timing inventory incomplete')
 require(set(run['rollouts'])==set(METHODS) and run['config']['case_id']=='official_899_start8' and run['config']['seed']==0,'Unexpected study scope')
 protocol_sha=pin(protocol_path,run['config']['protocol_sha256']);protocol=read(protocol_path)
 require(protocol['chunks']==6 and protocol['stitched_frames']==25 and protocol['nominal_source_fps']==5,'Wrong longer-horizon protocol')
 pin(template_path);pin(Path(__file__).resolve())
 reference_path=run_path/'reference.npz';pin(reference_path,run['reference_sha256']);reference=load_npz(reference_path)
 initial=reference['initial'];mask_native=reference['mask'];mask=mask_native.astype(bool);indices=reference['frame_indices'];seconds=reference['nominal_seconds'];factual=reference['factual_reference']
 require(initial.shape==(3,3,192,320) and initial.dtype==np.float32 and mask.shape==(192,320) and mask.any(),'Invalid fixed reference/mask')
 require(np.all((mask_native==0)|(mask_native==1)) and np.array_equal(indices,np.arange(8,33)) and np.array_equal(seconds,np.arange(25)/5.),'Unexpected timeline/mask')
 require(factual.shape==(3,25,3,192,320) and factual.dtype==np.float32 and np.isfinite(factual).all() and factual.min()>=0 and factual.max()<=1,'Invalid recorded replay context')
 require(exact(factual[:,0],initial),'Recorded initial frame differs from fixed observed initial')
 recorded=np.abs(factual[1].astype(np.float64)-initial[1].astype(np.float64))[...,mask].mean(axis=(1,2)).tolist()
 output.mkdir(parents=True,exist_ok=False)
 for sub in ('media','assets/crops','assets/recorded','evidence'):(output/sub).mkdir(parents=True,exist_ok=False)
 rows=[];media=[];metrics={};artifact_records={};copied_evidence=[];tiles={}
 def copy_evidence(source,name):
  pin(source);target=output/'evidence'/name;shutil.copyfile(source,target);require(sha(target)==pins[str(source)],'Evidence copy changed');copied_evidence.append({'path':'evidence/'+name,'sha256':sha(target)})
 for source,name in ((run_path/'run.json','run.json'),(audit_path,'independent_verification.json'),(protocol_path,'protocol.json')):copy_evidence(source,name)
 ys,xs=np.nonzero(mask);crop=(max(0,int(xs.min())-14),max(0,int(ys.min())-14),min(320,int(xs.max())+15),min(192,int(ys.max())+15))
 padded=np.pad(mask,1);inside=padded[1:-1,1:-1]&padded[:-2,1:-1]&padded[2:,1:-1]&padded[1:-1,:-2]&padded[1:-1,2:];boundary=mask&~inside
 def display(a):return np.rint(np.clip(a.transpose(1,2,0),0,1)*255).astype(np.uint8)
 def annotated(a):
  rgb=display(a);rgb[boundary]=[225,111,18];return Image.fromarray(rgb)
 annotated(initial[1]).save(output/'assets/initial_mask_view1.png')
 for v in range(3):
  for t in range(25):Image.fromarray(display(factual[v,t])).save(output/'assets/recorded'/f'view{v}_{t:02d}.png')
 for method in METHODS:
  entry=run['rollouts'][method];relative_member(entry['path']);record_path=run_path/entry['path'];require(record_path==run_path/method/'rollout.json','Unexpected rollout record location')
  pin(record_path,entry['record_sha256']);rr=read(record_path);folder=record_path.parent
  require(rr['status']=='completed' and rr['method']==method and rr['frames']==25 and rr['fps']==5 and rr['selected_view']==1,'Unexpected rollout metadata')
  inventory={x['path']:x for x in rr['artifacts']};expected={'rollout.npz'}|{f'{b}_view{v}.mp4' for b in ('a','b') for v in range(3)}
  require(len(rr['artifacts'])==len(expected) and set(inventory)==expected,'Rollout artifact inventory differs')
  for name,meta in inventory.items():relative_member(name);pin(folder/name,meta['sha256']);require((folder/name).stat().st_size==meta['bytes'],'Native artifact size changed')
  artifact_records[method]={'record_sha256':entry['record_sha256'],'artifacts':rr['artifacts']};copy_evidence(record_path,'rollout_'+method+'.json')
  data=load_npz(folder/'rollout.npz');require(set(data)=={'generated_a','generated_b','initial','mask','frame_indices','nominal_seconds'},'Unexpected stitched array inventory')
  for key,expected_array in [('initial',initial),('mask',mask_native),('frame_indices',indices),('nominal_seconds',seconds)]:require(exact(data[key],expected_array),'Shared initial/timeline changed: '+method+'/'+key)
  metrics[method]={}
  for b in ('a','b'):
   generated=data['generated_'+b];require(generated.shape==(3,25,3,192,320) and generated.dtype==np.float32 and np.isfinite(generated).all() and generated.min()>=0 and generated.max()<=1,'Invalid native display arrays')
   tiles[(method,b)]=(generated[1].transpose(0,2,3,1)*255).astype(np.uint8)
   drift=np.abs(generated[1].astype(np.float64)-initial[1].astype(np.float64))[...,mask].mean(axis=(1,2))
   metrics[method]['drift_'+b]=drift.tolist()
   require(np.allclose(drift,audit['recomputed_metrics_float64'][method]['per_frame_drift_'+b],rtol=1e-12,atol=1e-15),'Review metric differs from independent audit')
   for t,value in enumerate(drift):
    require(math.isclose(value,rr['metrics_per_frame'][t]['anchor_'+b],rel_tol=1e-12,abs_tol=1e-15),'Review metric differs from native record')
    rows.append({'source_kind':'generated_prediction','method':method,'branch':'replay' if b=='a' else 'hold','camera':1,'slot':t,'frame_index':int(indices[t]),'nominal_seconds':float(seconds[t]),'mask_pixels':int(mask.sum()),'background_drift_float01':float(value)})
    annotated(generated[1,t]).crop(crop).save(output/'assets/crops'/f'{method}_{b}_{t:02d}.png')
   for v in range(3):
    name=f'{b}_view{v}.mp4';dest=f'media/{method}_{b}_view{v}.mp4';shutil.copyfile(folder/name,output/dest);digest=sha(output/dest);require(digest==inventory[name]['sha256'],'Original video bytes changed during copy')
    media.append({'path':dest,'method':method,'branch':'replay' if b=='a' else 'hold','camera':v,'source_relative_to_run':method+'/'+name,'sha256':digest,'bytes':(output/dest).stat().st_size,'fps':5,'frames':25,'reencoded':False})
  metrics[method]['drift_mean']=((np.asarray(metrics[method]['drift_a'])+np.asarray(metrics[method]['drift_b']))/2).tolist()
  metrics[method]['pair_gap']=np.abs(data['generated_a'][1].astype(np.float64)-data['generated_b'][1].astype(np.float64))[...,mask].mean(axis=(1,2)).tolist()
  require(np.allclose(metrics[method]['pair_gap'],audit['recomputed_metrics_float64'][method]['per_frame_pair_difference'],rtol=1e-12,atol=1e-15),'Pair metric mismatch')
  del data
 for t,value in enumerate(recorded):rows.append({'source_kind':'recorded_replay_evaluation_context','method':'recorded_reference','branch':'replay_recording','camera':1,'slot':t,'frame_index':int(indices[t]),'nominal_seconds':float(seconds[t]),'mask_pixels':int(mask.sum()),'background_drift_float01':value})
 with (output/'metrics_per_frame.csv').open('x',newline='') as f:writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 mosaic=make_mosaic(output,tiles,pin);del tiles
 plot_box=make_plots(output,metrics,recorded)
 public={'run_id':run_path.name,'run_sha256':run_sha,'case_id':'official_899_start8','seed':0,'fps':5,'frames':25,'frame_indices':indices.tolist(),'nominal_seconds':seconds.tolist(),'metrics':metrics,'recorded_replay_drift':recorded,'mask_pixels':int(mask.sum()),'crop_xyxy':crop,'plot_box':plot_box}
 (output/'metrics.json').write_text(json.dumps(public,indent=2,allow_nan=False)+'\n')
 def cards(branch):
  return '\n'.join(f'<article class="card method" style="--method-color:{COLORS[m]}"><div class="cardhead"><h3>{LABELS[m]}</h3><small>{m}</small></div><video data-method="{m}" data-branch="{branch}" src="media/{m}_{branch}_view1.mp4" controls muted playsinline preload="metadata" aria-label="{LABELS[m]}, {"recorded-action prediction" if branch=="a" else "held-pose prediction"}"></video><div class="cardfoot"><span id="{m}_{branch}_metric" class="metric">View 1 drift</span><a id="{m}_{branch}_download" href="media/{m}_{branch}_view1.mp4" download>Open / download clip</a></div><div class="crop" hidden><small>View 1 measured patch · annotated analysis crop</small><img id="{m}_{branch}_crop" src="assets/crops/{m}_{branch}_00.png" alt="Annotated generated view-1 patch"><small>Orange outlines the fixed mask; surrounding pixels provide context.</small></div></article>' for m in METHODS)
 context='<div class="recorded"><h3>Recorded replay context — evaluation only</h3><img id="recorded" src="assets/recorded/view1_00.png" alt="Recorded replay frame for context, not a model prediction"><p id="recordedTime">Recorded frame 8 · nominal 0.0 s · view 1</p><p class="muted">These are the actual recorded replay frames, shown separately. They were loaded after predictions for evaluation. They are not future conditioning and are not ground truth for the held-pose branch. Their dashed drift trace shows how this same mask varies in the recorded replay.</p></div>'
 links='\n'.join(f'<li><a href="{x["path"]}" download>{LABELS[x["method"]]} · {x["branch"]} · view {x["camera"]}</a></li>' for x in media)
 page=template_path.read_text()
 for marker,value in {'@@REPLAY_CARDS@@':cards('a'),'@@HOLD_CARDS@@':cards('b'),'@@RECORDED_CONTEXT@@':context,'@@DOWNLOAD_LINKS@@':links,'@@DATA@@':json.dumps(public,allow_nan=False).replace('</','<\\/')}.items():require(page.count(marker)==1,'Missing template marker '+marker);page=page.replace(marker,value)
 require(not re.search(r'@@[A-Z_]+@@',page),'Unresolved template marker')
 (output/'index.html').write_text(page)
 readme='''Five-second prediction review — November 30, 2026

Quickest viewing: open comparison_view1.mp4 in an ordinary video player. It shows all six selected-view predictions together, with method/branch labels, for 25 frames at5fps. This is a newly encoded display mosaic assembled from native RGB arrays in their saved time order; tiles are not interpolated, slowed or repeated. The individual18 original MP4s remain unchanged.\n\nExtract the whole ZIP, then open CS689_5second_review/index.html on your own computer. Keep the media, assets and evidence folders beside it. No server, Python, internet or GPU is needed. If shared playback is unavailable, open the MP4s directly with your local video player.

There are 18 ORIGINAL model-prediction videos: three methods × recorded-action replay/held-pose branches × three cameras. Each has 25 frames at 5 fps (5s encoded duration, 0–4.8s nominal first-to-last frame span). Six successive prediction chunks produce this longer sequence. Original MP4s are copied without reencoding; the raw native evidence is unchanged.

The default grid has six view-1 videos. Switch cameras, play all, pause, or use frame buttons. The timeline and speed controls describe nominal model time. Slower optional playback does not change the prediction horizon. Chunk hand-offs retain the earlier endpoint and discard the later regenerated current slot. Separate seam diagnostics remain in the copied native rollout metadata.

Background drift is mean absolute RGB difference from the observed initial frame, within the original fixed view-1 mask. Plots use native saved float32 pixels with FP64 reduction, not compressed-video pixel measurements. The first plotted slot is generated current-time; summary future means exclude that slot. The dashed recorded-replay trace measures actual recorded variation in the same mask. That recording is evaluation context only, not future conditioning or held-pose ground truth. The longer-horizon physical validity of the mask is unverified.

Annotated initial and patch PNGs are derived analysis displays: clip/round saved float01 values to uint8, add an orange mask outline, and crop a fixed bounding box plus 14px context. Original videos have no overlays. Recorded context PNGs are rounded display conversions of the saved factual reference. Static SVG plots can be saved separately. Complete per-frame values are in metrics_per_frame.csv and metrics.json.

One development start, seed0, six chunks, fixed native model. The replay includes orientation wrapping and later gripper changes; this is not a duration-only causal test. Different methods/branches feed their own generated endpoints into later chunks. No final holdout, action accuracy, physical realism, new-scene generalization or preferred-method claim is supplied by this viewer. Notes are optional user text; opening the page is not a completed human review.

provenance.json identifies the completed run, passed independent audit and every included source. The ZIP sidecar verifies every member. A browser rendering test is recorded separately if available; the builder validates local paths and data/byte integrity.
'''
 (output/'README.txt').write_text(readme)
 payloads=sorted(p for p in output.rglob('*') if p.is_file());manifest=[{'path':p.relative_to(output).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in payloads]
 provenance={'status':'passed_review_build','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'builder_sha256':sha(__file__),'template_sha256':pins[str(template_path)],'source_run':str(run_path),'run_sha256':run_sha,'audit_sha256':audit_sha,'protocol_sha256':protocol_sha,'media':media,'derived_comparison':mosaic,'artifacts_by_method':artifact_records,'included_files_except_this_manifest':manifest,'input_hashes':pins,'metrics_source':'Native clamped float32 RGB arrays; FP64 absolute differences inside original view1 mask, all25 slots retained.','recorded_context_source':'reference.npz, evaluation only; never held-pose ground truth.','mask_pixels':int(mask.sum()),'crop_xyxy':crop,'generated_analysis_crops':150,'recorded_context_stills':75,'original_video_reencoding':False,'derived_comparison_video_encoding':True,'model_calls':0,'gpu_allocations':0,'human_review_completed':False,'human_labels_created':0,'html_browser_render_tested':False,'nominal_first_last_span_seconds':4.8,'encoded_video_seconds':5,'all_original_video_bytes_preserved':True}
 (output/'provenance.json').write_text(json.dumps(provenance,indent=2,allow_nan=False)+'\n')
 # Static local-link and source-integrity checks; no network/browser is required.
 static_links=re.findall(r'(?:src|href)="([^"]+)"',page)
 for link in static_links:
  require(not re.match(r'(?:https?:|/|\.\.)',link),'External/absolute HTML dependency');relative_member(link);require((output/link).is_file(),'Missing local HTML asset: '+link)
 require(len(media)==18 and len(re.findall(r'<video\b',page))==6,'Wrong review video inventory')
 for p,digest in pins.items():require(sha(p)==digest,'Native/review source changed during build: '+p)
 archive_path.parent.mkdir(parents=True,exist_ok=True);partial=archive_path.with_suffix('.zip.partial')
 allfiles=sorted(p for p in output.rglob('*') if p.is_file());expected={p.relative_to(output).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in allfiles}
 with zipfile.ZipFile(partial,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
  for p in allfiles:z.write(p,PREFIX+p.relative_to(output).as_posix())
 with zipfile.ZipFile(partial) as z:
  require(len(z.namelist())==len(set(z.namelist()))==len(expected) and set(z.namelist())=={PREFIX+n for n in expected},'Archive inventory differs')
  for name,meta in expected.items():
   info=z.getinfo(PREFIX+name);require(info.file_size==meta['bytes'] and not stat.S_ISLNK(info.external_attr>>16),'Bad ZIP member size/type')
   h=hashlib.sha256()
   with z.open(PREFIX+name) as f:
    for block in iter(lambda:f.read(1048576),b''):h.update(block)
   require(h.hexdigest()==meta['sha256'],'ZIP member differs: '+name)
 for p,digest in pins.items():require(sha(p)==digest,'Input changed during packing: '+p)
 require({p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}==set(expected),'Review inventory changed during packing')
 for name,meta in expected.items():require(sha(output/name)==meta['sha256'],'Review file changed during packing')
 os.link(partial,archive_path);partial.unlink()
 with (output/'comparison_view1.mp4').open('rb') as source,comparison_copy.open('xb') as destination:shutil.copyfileobj(source,destination)
 require(sha(comparison_copy)==mosaic['sha256'],'Standalone comparison copy changed')
 with comparison_copy.with_suffix('.json').open('x') as f:json.dump({'run_sha256':run_sha,'audit_sha256':audit_sha,'source_review_file':str(output/'comparison_view1.mp4'),**mosaic},f,indent=2);f.write('\n')
 result={'status':'passed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'review_directory':str(output),'archive':str(archive_path),'archive_bytes':archive_path.stat().st_size,'archive_sha256':sha(archive_path),'archive_members':len(expected),'archive_all_member_hashes_and_sizes_verified':True,'all_input_hashes_unchanged':True,'all18_original_video_hashes_match':True,'all_local_links_resolve':True,'html_browser_render_tested':False,'run_sha256':run_sha,'audit_sha256':audit_sha,'media_count':18,'selected_view_default_clips':6,'frames_per_clip':25,'fps':5,'derived_comparison':mosaic,'standalone_comparison':str(comparison_copy),'elapsed_seconds':time.monotonic()-started,'files':expected}
 with archive_path.with_suffix('.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 with archive_path.with_suffix('.zip.sha256').open('x') as f:f.write(result['archive_sha256']+'  '+archive_path.name+'\n')
 (HERE/'review_build_verification.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--audit',type=Path,default=HERE/'independent_verification.json');p.add_argument('--output',type=Path,default=HERE/'review');p.add_argument('--archive',type=Path,default=ROOT/'artifacts/CS689Zhengzhong_5second_review_20261130.zip');a=p.parse_args()
 if not a.build:print('Prepared only. Build after the independent native audit passes: --build --run <completed native run directory>');return
 if a.run is None:p.error('--run is required with --build')
 build(a.run,a.audit,a.output,a.archive)
if __name__=='__main__':main()
