"""Export the requested unlabeled 2x2 grids from completed native25-frame rollouts."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
import imageio_ffmpeg
from PIL import Image
ROOT=Path('/home/shig/CS689Zhengzhong')
METHODS=('M0','B_anchor','M2_full','M2_quarter')
CASES=('official_18599_start14','official_199_start6')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def decode(path):
 stream=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24',output_params=['-threads','1']);meta=next(stream);w,h=meta['size']
 return np.stack([np.frombuffer(x,np.uint8).reshape(h,w,3).copy() for x in stream]),meta
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);args=p.parse_args()
run=Path(args.run);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
record=json.loads((run/'run.json').read_text());run_sha=sha(run/'run.json')
assert record['status']=='completed' and record['sources_unchanged'] and record['frozen_state_unchanged']
assert record['config']['case_ids']==list(CASES) and record['config']['methods']==list(METHODS)
reports=[]
for case in CASES:
 episode=case.split('_')[1];target=out/f'CS689_{episode}_view1_5seconds_2x2.mp4'
 assert not target.exists(),'Refuse to overwrite prior video'
 tiles=[];sources=[]
 for method in METHODS:
  folder=run/case/method;meta=json.loads((folder/'rollout.json').read_text());path=folder/'rollout.npz'
  pin=next(x['sha256'] for x in meta['artifacts'] if x['path']=='rollout.npz')
  assert sha(path)==pin and meta['frames']==25 and meta['fps']==5
  with np.load(path,allow_pickle=False) as a:
   x=a['generated_a'];assert x.shape==(3,25,3,192,320)
   tiles.append((x[1].transpose(0,2,3,1)*255).astype(np.uint8))
  sources.append({'method':method,'native_path':str(path),'native_sha256':pin,'rollout_record_sha256':sha(folder/'rollout.json')})
 grid=np.concatenate((np.concatenate(tiles[:2],axis=2),np.concatenate(tiles[2:],axis=2)),axis=1)
 assert grid.shape==(25,384,640,3)
 positions=((0,0),(320,0),(0,192),(320,192))
 for t,(x,y) in zip(tiles,positions):assert np.array_equal(grid[:,y:y+192,x:x+320],t)
 command=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pixel_format','rgb24','-video_size','640x384','-framerate','5','-i','pipe:0','-an','-c:v','libx264','-preset','medium','-crf','12','-pix_fmt','yuv420p','-frames:v','25','-threads','1','-movflags','+faststart',str(target)]
 subprocess.run(command,input=grid.tobytes(),check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 decoded,metadata=decode(target)
 assert decoded.shape==grid.shape and metadata['fps']==5 and abs(metadata['duration']-5)<1e-9
 for source,t,(x,y) in zip(sources,tiles,positions):
  diff=np.abs(decoded[:,y:y+192,x:x+320].astype(np.int16)-t.astype(np.int16));per=diff.mean(axis=(1,2,3))
  assert diff.mean()<2.5 and per.max()<2.5
  source.update(tile_xy=[x,y],preencoding_tile_exact=True,encoded_rgb_mae_255=float(diff.mean()),encoded_max_frame_rgb_mae_255=float(per.max()))
 for index in (0,12,24):Image.fromarray(decoded[index]).save(out/f'{episode}_comparison_frame{index:02d}.png')
 report={'status':'passed','case_id':case,'episode':episode,'seed':0,'branch':'a','branch_meaning':'recorded pose replay','view_index':1,'layout':list(METHODS),'layout_order':'top-left,top-right,bottom-left,bottom-right','text_labels':False,'borders':False,'resizing':False,'slowdown':False,'interpolation':False,'loop_or_repeated_padding':False,'run':str(run),'run_sha256':run_sha,'sources':sources,'video':str(target),'video_sha256':sha(target),'bytes':target.stat().st_size,'decoded_shape':list(decoded.shape),'metadata':metadata,'frames':25,'fps':5,'playback_seconds':5,'first_last_nominal_span_seconds':4.8,'ffmpeg_command':command,'builder_sha256':sha(Path(__file__))}
 (out/f'CS689_{episode}_video_validation.json').write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
assert sha(run/'run.json')==run_sha
(out/'comparison_video_manifest.json').write_text(json.dumps({'status':'passed','videos':reports},indent=2)+'\n')
print(json.dumps([{'path':r['video'],'bytes':r['bytes'],'sha256':r['video_sha256'],'duration':5} for r in reports],indent=2))
