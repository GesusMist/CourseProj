"""Package a compact, verified offline review; native tensors remain in the workspace."""
import hashlib,json,zipfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
RUN=ROOT/'results/milestone2/user_background_20261130_b02a3f53072aa9706699'
DEST=ROOT/'artifacts/CS689Zhengzhong_user_background_study_20261130.zip'
TEMP=DEST.with_suffix('.zip.partial')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
assert not DEST.exists() and not TEMP.exists(), 'Refuse overwriting an archive or incomplete build'
r=read(RUN/'run.json');assert r['status']=='completed' and r['sources_unchanged'] and r['frozen_state_unchanged']
a=read(HERE/'independent_new_generation_verification.json');assert a['status']=='passed' and a['run_sha256']==sha(RUN/'run.json')
s=read(ROOT/'results/analysis/user_background_new_generation_20261130/summary.json');assert s['status']=='passed'
derived=read(HERE/'independent_new_summary_verification.json');assert derived['status']=='passed'
assert derived['summary_sha256']==sha(ROOT/'results/analysis/user_background_new_generation_20261130/summary.json')
account=read(HERE/'job_accounting.json');assert account['all_recorded_accounting_final'] and not account['active_project_jobs']
job=read(ROOT/'manifests/jobs/3289324.json');assert job['status']=='completed_validated'
report=(ROOT/'docs/user_background_study_20261130.md').read_text()
assert 'Working status' not in report and 'Pending terminal job' not in report
render=read(HERE/'report_final_checks.json');assert render['status']=='passed' and render['draft'] is False
assert render['report_manifest_sha256']==sha(HERE/'report/report_manifest.json')
assert render['html_sha256']==sha(HERE/'report/index.html')
claims=read(HERE/'final_report_claim_review.json');assert claims['status']=='passed'
assert all(sha(ROOT/n)==h for n,h in claims['inputs'].items())
files={}
def add(p):
 if p.is_file() and p.name!='current_work.json' and '__pycache__' not in p.parts and p.suffix not in {'.pyc','.tmp'}:
  name=str(p.relative_to(ROOT));assert name not in files;files[name]=p
for rel in ['docs/user_background_study_20261130.md','STATUS.md','README.md','docs/decisions.md','docs/blockers.md','artifacts/CS689_marked_background_regions.json','manifests/jobs/3289324.json','slurm/user_background.sbatch','configs/milestone2/user_background_20261130.yaml','scripts/run_user_background_study.py']:
 add(ROOT/rel)
for rel in ['docs/environment/user_background_20261130','annotations/user_background_20261130','results/analysis/user_background_20261130','results/analysis/user_background_new_generation_20261130']:
 for p in sorted((ROOT/rel).rglob('*')):add(p)
for p in sorted(RUN.rglob('*')):
 # Includes120 MP4, native metric records, gradients' diagnostic metadata, provenance,
 # source manifest/snapshot. NPZ inputs, arrays and gradients remain unbundled.
 if p.is_file() and p.suffix!='.npz':add(p)
for name in ['cs689-user-background-3289324.out','cs689-user-background-3289324.err']:add(ROOT/'logs/slurm'/name)
assert sum(n.endswith('.mp4') for n in files)==120
assert not any(n.endswith('.npz') or n=='configs/local.yaml' or '/.git/' in n for n in files)
intro='''# User-background study review — November 30, 2026

Start with docs/environment/user_background_20261130/report/index.html after extracting the ZIP. It works locally in a browser, without HPRC web hosting or a network connection. The readable research narrative is docs/user_background_study_20261130.md. The CSV historical_case_summary.csv contains all 15 input evaluations; new generation is separately under results/analysis/user_background_new_generation_20261130/.

This compact review contains the exact returned masks, propagation provenance, old-video rescoring, temporal diagnostics, the completed new three-input/two-seed experiment's120 cameraMP4 files, numerical records, source snapshot, independent audits and final allocation accounting. It excludes model weights, the environment, and the new run's native generated-video and gradient tensors. Those tensors remain in the project workspace and are required to rerun numerical audits. The preserved source snapshot does embed six original cached input NPZ files and the historical M0 bridge arrays; it is not a complete native-output backup. This is a review package, not a standalone numerical reproduction backup. Historical baseline native outputs are in earlier project archives. Absolute paths in execution records preserve provenance and require explicit relocation for reexecution.

The new generated clips are five frames at5 FPS (one second display), not new five-second predictions. The old five-second result is separately rescored on one input/seed. Technical controls and repeated windows/seeds are not independent scenes. Background scores do not establish action accuracy. The final holdout is unused. No coursework was submitted.

The adjacent integrity JSON verifies every bundled file and the complete ZIP. Older archives are unchanged. Open README.md/STATUS.md for broader history; links to older artifacts require their separate archives.
'''
# Take source identities before writing; no hash manifest includes its own bytes.
source_hashes={n:sha(p) for n,p in files.items()}
root='CS689Zhengzhong/'
with zipfile.ZipFile(TEMP,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 z.writestr(root+'START_HERE.md',intro)
 for n,p in sorted(files.items()):z.write(p,root+n)
verified={}
with zipfile.ZipFile(TEMP) as z:
 names=z.namelist();assert len(names)==len(set(names))==len(files)+1
 assert z.testzip() is None
 for n in names:
  data=z.read(n);digest=hashlib.sha256(data).hexdigest();relative=n[len(root):]
  assert n.startswith(root) and '..' not in Path(n).parts
  if relative=='START_HERE.md':assert data==intro.encode()
  else:assert digest==source_hashes[relative]
  verified[n]={'bytes':len(data),'sha256':digest}
assert all(sha(p)==source_hashes[n] for n,p in files.items()), 'An input changed during packaging'
assert not DEST.exists()
TEMP.rename(DEST)
out={'status':'passed','created_utc':datetime.now(timezone.utc).isoformat(),'archive':str(DEST.relative_to(ROOT)),'bytes':DEST.stat().st_size,'sha256':sha(DEST),'members':len(verified),'files':verified,'new_generated_native_npz_included':False,'embedded_snapshot_cached_inputs_and_historical_m0_arrays':True,'scope':'offline results review; native arrays needed for reanalysis remain in workspace','new_run_sha256':sha(RUN/'run.json'),'source_inputs_unchanged':True}
side=DEST.with_suffix('.integrity.json');assert not side.exists();side.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
DEST.with_suffix('.zip.sha256').write_text(out['sha256']+'  '+DEST.name+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='files'},indent=2))
