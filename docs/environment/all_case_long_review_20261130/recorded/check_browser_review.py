#!/usr/bin/env python3
"""Small real file:// playback check using an existing isolated /tmp browser."""
import hashlib,json,os,sys
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
setup=json.loads(Path('/tmp/cs689_browser_test_location.json').read_text())
sys.path.insert(0,setup['site_packages'])
os.environ['PLAYWRIGHT_BROWSERS_PATH']=setup['browser_cache']
browser_tmp=Path(setup['temporary_root'])/'tmp';browser_tmp.mkdir(exist_ok=True)
os.environ['TMPDIR']=str(browser_tmp)
from playwright.sync_api import sync_playwright
out=HERE/'browser_check';out.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
record={'kind':'real_browser_source_context_check','created_utc':datetime.now(timezone.utc).isoformat(),
        'html_sha256':sha(HERE/'review/index.html'),'manifest_sha256':sha(HERE/'review/manifest.json'),
        'script_sha256':sha(Path(__file__)),'page_errors':[],'external_requests':[],'checks':[]}
try:
 with sync_playwright() as p:
  browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
  record['browser_version']=browser.version
  page=browser.new_page(viewport={'width':1440,'height':1100})
  page.on('pageerror',lambda e:record['page_errors'].append(str(e)))
  page.on('request',lambda r:record['external_requests'].append(r.url) if r.url.startswith(('http://','https://')) else None)
  page.goto((HERE/'review/index.html').as_uri(),wait_until='load')
  assert page.locator('video').count()==15
  assert page.locator('article').count()==15
  record['checks'].append('All 15 source-context cards and video controls rendered')
  for index in [0,1,10]:
   actual=page.locator('video').nth(index).evaluate('''async v => {
    v.muted=true;v.load();
    await Promise.race([new Promise((resolve,reject)=>{v.addEventListener('loadedmetadata',resolve,{once:true});v.addEventListener('error',()=>reject(new Error('video error '+v.error?.code)),{once:true});}),new Promise((_,reject)=>setTimeout(()=>reject(new Error('metadata timeout')),8000))]);
    await v.play();await new Promise(resolve=>setTimeout(resolve,300));v.pause();
    return {duration:v.duration,width:v.videoWidth,height:v.videoHeight,currentTime:v.currentTime,readyState:v.readyState,error:v.error?.code||null};
   }''')
   assert actual['duration']==5 and actual['width']==664 and actual['height']==300
   assert actual['currentTime']>0 and actual['error'] is None
   record['checks'].append({'case_index':index,'actual_browser_playback':actual})
  page.locator('video').nth(1).evaluate('v => {v.currentTime=1.4;}')
  page.wait_for_timeout(150)
  t=page.locator('video').nth(1).evaluate('v=>v.currentTime')
  assert abs(t-1.4)<1e-9
  record['checks'].append('Case 2 video seeks to editor image at 1.4 seconds')
  page.screenshot(path=str(out/'desktop_1440.png'),full_page=False)
  assert not record['page_errors'] and not record['external_requests']
  record['checks'].append('No JavaScript page errors or external network requests')
  browser.close()
 record['status']='passed'
except Exception as e:
 record['status']='failed';record['error']=repr(e)
record['finished_utc']=datetime.now(timezone.utc).isoformat()
(out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
if record['status']!='passed':raise SystemExit(1)
