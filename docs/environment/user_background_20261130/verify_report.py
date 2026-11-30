#!/usr/bin/env python3
"""Proportional local report checks: source values, links, and actual browser rendering."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys
from datetime import datetime,timezone
from html.parser import HTMLParser
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
REPORT=HERE/'report'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
class Links(HTMLParser):
 def __init__(self):super().__init__();self.refs=[];self.ids=set();self.images=[]
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'id'in a:self.ids.add(a['id'])
  if tag=='a'and'href'in a:self.refs.append(a['href'])
  if tag=='img':self.refs.append(a['src']);self.images.append(a['src'])


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--draft',action='store_true');args=ap.parse_args()
 checks=0;problems=[]
 def check(ok,label):
  nonlocal checks
  checks+=1
  if not bool(ok):problems.append(label)
 manifest=read(REPORT/'report_manifest.json');check(manifest['new_generation_included']==(not args.draft),'new data availability explicitly represented')
 check(manifest['status']==('draft_waiting_for_new_generation_audit' if args.draft else 'completed'),'report state')
 for path,digest in manifest['inputs'].items():check(sha(ROOT/path)==digest,'input pin '+path)
 for member in manifest['members']:
  path=REPORT/member['path'];check(path.is_file()and path.stat().st_size==member['bytes']and sha(path)==member['sha256'],'report member '+member['path'])
 markup=(REPORT/'index.html').read_text();parser=Links();parser.feed(markup)
 for ref in parser.refs:
  if ref.startswith('#'):check(ref[1:] in parser.ids,'in-page link '+ref)
  else:check('://'not in ref and (REPORT/ref).is_file(),'local relative link '+ref)
 check(len(parser.images)==(2 if args.draft else 3),'expected figure inventory')
 old=read(REPORT/'data/historical_summary.json');figure_rows=rows(REPORT/'data/mask_sensitivity_values.csv')
 check(len(figure_rows)==12,'12 source contrasts in figure1')
 for row in figure_rows:
  candidates=[x for x in old['aggregate_contrasts'] if x['group']=='strict_matrix' and x['reference_method']=='B_anchor' and all(x[k]==row[k] for k in ('mask_version','view_scope','method','metric'))]
  check(len(candidates)==1,'unambiguous source contrast')
  r=candidates[0]
  for key,oldkey in [('value','value'),('anchoring_reference','reference'),('absolute_change','delta'),('relative_percent_change','percent_change')]:check(float(row[key])==r[oldkey],'exact source figure1 value '+key)
  check(f'{r["percent_change"]:+.4f}%' in markup,'explicit small contrast label')
 friendly=rows(REPORT/'data/historical_case_summary.csv')
 check(len(friendly)==45 and len({x['case_id'] for x in friendly})==15,'all15cases45case-methodrows')
 for row in friendly:
  for key in ('both_views_drift','both_views_pair_gap'):check(f'{float(row[key]):.6f}' in markup,'all-case table metric present')
 temporal=read(REPORT/'data/temporal_summary.json');tr=rows(REPORT/'data/temporal_values.csv');check(len(tr)==7,'7 method/scope temporal rows')
 for row in tr:
  r=next(x for x in temporal['aggregates'] if x['campaign']==row['campaign'] and x['method_label']==row['method_label'] and x['branch']=='branch_mean' and x['view_scope']=='both_external_equal')
  for key in ('R0','Dobs','Dself'):check(float(row[key])==r[key],'exact temporal figure value '+key)
 check('not additive error components' in markup and 'static control' in markup,'temporal interpretations explicit')
 if not args.draft:
  new=read(REPORT/'data/new_generation_summary.json');vr=rows(REPORT/'data/new_generation_figure_values.csv');ur=rows(REPORT/'data/new_generation_per_unit.csv')
  check(len(vr)==24,'all6units2methods2metrics displayed')
  for row in vr:
   a=next(x for x in ur if x['case_id']==row['case_id'] and x['seed']==row['seed'] and x['method']=='B_anchor' and x['generation']=='new' and x['view_scope']=='both_external_equal')
   b=next(x for x in ur if x['case_id']==row['case_id'] and x['seed']==row['seed'] and x['method']==row['method'] and x['generation']=='new' and x['view_scope']=='both_external_equal')
   check(float(row['value'])==float(b[row['metric']]) and float(row['new_anchor_reference'])==float(a[row['metric']]),'independent paired source binding')
   expected=100*(float(b[row['metric']])/float(a[row['metric']])-1)
   check(float(row['relative_percent_change'])==expected,'unit relative change arithmetic')
  check('All six historical M0 pairs are reused' in markup and 'only the first unit' in markup,'M0 reuse disclosure')
  check('changes both region support and the number of guided cameras' in markup,'combined intervention disclosed')
  gallery=read(REPORT/'data/video_gallery_manifest.json')
  check(len(gallery)==120 and len({r['path'] for r in gallery})==120,'all120 unique MP4 links')
  check(sum(r['technical_control'] for r in gallery)==12,'12controlvideos separated')
  for row in gallery:
   path=ROOT/row['path'];check(path.is_file() and sha(path)==row['sha256'],'audited linked gallery video '+row['path'])
   check((REPORT/row['relative_html_path']).resolve()==path.resolve(),'portable project-relative video binding')
  check(len({r for r in parser.refs if r.endswith('.mp4')})==120,'every MP4 has direct HTML link')
 # Existing isolated browser installation; no project environment install or external requests.
 setup=read(Path('/tmp/cs689-browser-test-loig3udy/setup.json'))
 os.environ['PLAYWRIGHT_BROWSERS_PATH']=setup['browser_cache'];sys.path.insert(0,setup['site_packages'])
 from playwright.sync_api import sync_playwright
 directory=HERE/('report_browser_draft' if args.draft else 'report_browser_final');directory.mkdir(exist_ok=False)
 requests=[];errors=[]
 with sync_playwright() as p:
  browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
  page=browser.new_page(viewport={'width':1440,'height':1050},device_scale_factor=1)
  page.on('request',lambda r:requests.append(r.url));page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto((REPORT/'index.html').as_uri(),wait_until='load')
  for img in page.locator('figure img').all():
   img.scroll_into_view_if_needed();img.evaluate('(img)=>img.decode()')
   check(img.evaluate('(img)=>img.naturalWidth>0 && img.naturalHeight>0'),'actual browser image decoded')
  page.locator('header').screenshot(path=str(directory/'header.png'))
  for key in ('old','temporal','new'):
   page.locator('#'+key+' h2').scroll_into_view_if_needed();page.screenshot(path=str(directory/(key+'.png')))
  check(page.locator('#cases tbody tr').count()==45,'browser all45case-methodrows')
  check(page.locator('figure').count()==(2 if args.draft else 3),'browser figure count')
  check(page.locator('#new').inner_text().find('awaiting')>=0 if args.draft else page.locator('#new').inner_text().find('awaiting')<0,'pending state vs final result')
  check(page.locator('body').evaluate('(x)=>x.scrollWidth <= window.innerWidth'),'desktop page fits viewport')
  if not args.draft:
   check(page.locator('video').count()==72,'72externalcamera players')
   unit=page.locator('#new details.video-unit').first;unit.evaluate('(e)=>e.open=true')
   player=unit.locator('video').first
   playback=player.evaluate('''async (v)=>{v.muted=true; await new Promise((resolve,reject)=>{let timer=setTimeout(()=>reject(new Error("metadata timeout")),10000);v.onloadedmetadata=()=>{clearTimeout(timer);resolve()};v.onerror=()=>{clearTimeout(timer);reject(new Error("video decode error "+v.error?.code))};v.load()});await v.play();return {duration:v.duration,width:v.videoWidth,height:v.videoHeight,paused:v.paused};}''')
   check(playback=={'duration':1,'width':320,'height':192,'paused':False},'actual local MP4 metadata and playback')
   page.wait_for_timeout(350);player.evaluate('(v)=>v.pause()')
   unit.screenshot(path=str(directory/'video_gallery.png'))
  page.set_viewport_size({'width':390,'height':844});page.locator('header').scroll_into_view_if_needed();page.screenshot(path=str(directory/'mobile_header.png'))
  check(page.locator('body').evaluate('(x)=>x.scrollWidth <= window.innerWidth'),'mobile page fits viewport; tables scroll locally')
  browser.close()
 check(not errors,'no browser script error');check(all(url.startswith('file:') for url in requests),'no network requests')
 result={'status':'passed' if not problems else 'failed','created_utc':datetime.now(timezone.utc).isoformat(),'checks':checks,'problems':problems,
         'scope':'Source-linked numerical table/figure data, complete local assets, and real Chromium desktop/mobile render; no native model audit repeated.',
         'report_manifest_sha256':sha(REPORT/'report_manifest.json'),'html_sha256':sha(REPORT/'index.html'),'draft':args.draft,
         'browser_requests':requests,'browser_errors':errors,'screenshots':[{'path':str(x.relative_to(ROOT)),'sha256':sha(x)} for x in sorted(directory.glob('*.png'))],
         'validator_sha256':sha(__file__)}
 dest=HERE/('report_draft_checks.json' if args.draft else 'report_final_checks.json');assert not dest.exists();dest.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ('browser_requests','screenshots')},indent=2))
 if problems:raise SystemExit(1)


if __name__=='__main__':main()
