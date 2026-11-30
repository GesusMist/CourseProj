#!/usr/bin/env python3
"""Actual-browser synthetic checks; outputs are NOT human review records."""
import argparse,copy,datetime,hashlib,json,os,pathlib,re,sys,traceback
import numpy as np
P=pathlib.Path;HERE=P(__file__).resolve().parent;ROOT=HERE.parents[1]
args=argparse.ArgumentParser();args.add_argument('--expected-sha',required=True);args.add_argument('--attempt',default='v1');a=args.parse_args()
setup=json.loads(P('/tmp/cs689_browser_test_location.json').read_text());sys.path.insert(0,setup['site_packages']);os.environ['PLAYWRIGHT_BROWSERS_PATH']=setup['browser_cache'];os.environ['TMPDIR']=setup['temporary_root']
from playwright.sync_api import sync_playwright
html=ROOT/'artifacts/CS689Zhengzhong_background_region_editor_20261130.html';sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest();assert sha(html)==a.expected_sha
out=HERE/'browser_checks';out.mkdir(exist_ok=True);tmp=P(setup['temporary_root'])/('editor_'+a.attempt);tmp.mkdir(exist_ok=False)
report={'kind':'actual_browser_synthetic_editor_test','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'html_sha256':a.expected_sha,'script_sha256':sha(__file__),'synthetic_only':True,'human_annotations_created':False,'project_environment_modified':False,'gpu_requested':False,'checks':[],'downloads':[],'page_errors':[],'external_requests':[]}
def check(ok,label):
 report['checks'].append({'label':label,'passed':bool(ok)})
 if not ok:raise AssertionError(label)
def normalized(d):d=copy.deepcopy(d);d.pop('exported_at');return d
def task(d,case='official_899_start8',view=1):return next(t for t in d['tasks'] if t['case_id']==case and t['view_index']==view)
def raster(t):
 r=t['mask_rle'];bits=[];b=r['start_value']
 for n in r['counts']:bits.extend([b]*n);b=1-b
 assert len(bits)==61440
 return np.asarray(bits,dtype=np.uint8).reshape(192,320)
def wanted(rects):
 z=np.zeros((192,320),dtype=np.uint8)
 for x0,y0,x1,y1,value in rects:z[y0:y1,x0:x1]=value
 return z
seq=0

def export(page,label):
 global seq
 seq+=1;target=tmp/f'{seq:02d}_{label}.json'
 with page.expect_download(timeout=10000) as pending:page.locator('#exportButton').click()
 pending.value.save_as(target);d=json.loads(target.read_text());report['downloads'].append({'label':label,'path':str(target),'sha256':sha(target)});return d,target

def ready(page):page.wait_for_function('!document.getElementById("markReviewed").disabled')
def zoom(page,value):page.locator('#zoom').select_option(str(value));ready(page)
def point(page,x,y):
 page.locator('#canvasScroll').scroll_into_view_if_needed();page.locator('#canvasScroll').evaluate('(e)=>{e.scrollLeft=0;e.scrollTop=0}');b=page.locator('#editor').bounding_box();return b['x']+x*b['width']/320,b['y']+y*b['height']/192

def rectangle(page,x0,y0,x1,y1):
 page.locator('#rectangleTool').click();p=point(page,x0,y0);q=point(page,x1,y1);page.mouse.move(*p);page.mouse.down();page.mouse.move(*q,steps=3);page.mouse.up()
def click_native(page,x,y):page.mouse.click(*point(page,x,y))
def import_file(page,path,expect='Imported'):
 page.locator('#message').evaluate('(e)=>e.textContent=""');page.locator('#importFile').set_input_files(str(path));page.wait_for_function('(s)=>document.getElementById("message").textContent.includes(s)',arg=expect,timeout=10000)

try:
 with sync_playwright() as p:
  browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage']);report['browser_version']=browser.version
  context=browser.new_context(viewport={'width':1440,'height':1100},accept_downloads=True);page=context.new_page();dialogs=[];policy={'accept':True}
  def dialog(d):dialogs.append(d.message);d.accept() if policy['accept'] else d.dismiss()
  page.on('dialog',dialog);page.on('pageerror',lambda e:report['page_errors'].append(str(e)));page.on('request',lambda r:report['external_requests'].append(r.url) if r.url.startswith(('http:','https:')) else None)
  page.goto(html.as_uri());ready(page);check(page.locator('#camera1').get_attribute('aria-pressed')=='true','file:// opens first case camera1');page.screenshot(path=str(out/f'initial_final_{a.attempt}_1440.png'),full_page=True)
  blank,blankpath=export(page,'blank');check(len(blank['tasks'])==30 and all(t['status']=='unreviewed' and t['selected_pixels']==0 for t in blank['tasks']),'blank export retains30 unreviewed empty tasks')
  page.locator('#showOld').check();page.locator('#showOld').uncheck();old,_=export(page,'old_overlay');check(task(old)['old_mask_overlay_seen'] and task(old)['selected_pixels']==0,'previous-mask overlay never copies pixels')
  expected=wanted([(30,20,70,45,1)])
  for scale in (1,2,4):
   if page.locator('#clearMask').is_enabled():page.locator('#clearMask').click()
   zoom(page,scale);rectangle(page,30,20,70,45);d,_=export(page,'rectangle_zoom'+str(scale));check(np.array_equal(raster(task(d)),expected),f'pixel-center rectangle exact at{scale}00% zoom')
  rectangle(page,100,70,130,90);union=wanted([(30,20,70,45,1),(100,70,130,90,1)]);d,_=export(page,'two_regions');check(np.array_equal(raster(task(d)),union),'separate rectangles form exact union')
  page.locator('#undo').click();d,_=export(page,'undo');check(np.array_equal(raster(task(d)),expected),'undo restores exact first raster')
  page.locator('#redo').click();d,_=export(page,'redo');check(np.array_equal(raster(task(d)),union),'redo restores exact union')
  page.locator('#eraseOperation').click();rectangle(page,40,25,50,35);erased=union.copy();erased[25:35,40:50]=0;d,_=export(page,'erased');check(np.array_equal(raster(task(d)),erased),'erase rectangle removes only selected native pixels');page.locator('#addOperation').click()
  page.locator('#camera0').click();ready(page);d,_=export(page,'other_camera_blank');check(task(d,view=0)['selected_pixels']==0 and np.array_equal(raster(task(d)),erased),'camera isolation retains camera1 and opens blank camera0')
  zoom(page,2);rectangle(page,10,10,30,30);page.locator('#preferred').check();page.locator('#notes').fill('SYNTHETIC TEST ONLY: camera0 note');d,_=export(page,'camera0_drawn');check(task(d,view=0)['selected_pixels']==400 and np.array_equal(raster(task(d)),erased),'camera0 drawing and notes leave camera1 unchanged')
  page.locator('.case-button').nth(1).click();ready(page);page.locator('#camera0').click();ready(page);case2=page.locator('#caseSubtitle').inner_text().split(' · ')[0];d,_=export(page,'second_case_blank');check(task(d,case2,0)['selected_pixels']==0 and task(d,view=0)['selected_pixels']==400,'case isolation retains previous case annotations')
  zoom(page,2);page.locator('#polygonTool').click();click_native(page,10.25,10.25);click_native(page,40.25,10.25);click_native(page,10.25,40.25)
  before=page.locator('#caseSubtitle').inner_text();page.locator('#nextCase').click();check(page.locator('#caseSubtitle').inner_text()==before and 'Finish the current shape' in page.locator('#message').inner_text(),'unfinished polygon blocks case navigation')
  got=[];page.on('download',lambda d:got.append(d));page.locator('#exportButton').click();check(not got and 'Finish the current shape' in page.locator('#message').inner_text(),'unfinished polygon blocks export');page.locator('#cancelShape').click();d,_=export(page,'cancel_polygon');check(task(d,case2,0)['selected_pixels']==0,'cancel polygon leaves native raster unchanged')
  page.locator('#reviewer').fill('SYNTHETIC TEST ONLY');page.locator('#brushTool').click();start=point(page,90.25,90.25);end=point(page,110.25,90.25);page.mouse.move(*start);page.mouse.down();page.mouse.move(*end,steps=3)
  saved=page.evaluate('''()=>{window.dispatchEvent(new Event('beforeunload',{cancelable:true}));const p=JSON.parse(document.getElementById('packData').textContent);return JSON.parse(localStorage.getItem('cs689-background-review:'+p.catalog.pack_id));}''')
  check(task(saved,case2,0)['selected_pixels']==0 and task(saved,case2,0)['status']=='unreviewed','interrupted brush autosave serializes pre-stroke valid state')
  page.locator('#editor').evaluate("e=>e.dispatchEvent(new PointerEvent('pointercancel',{bubbles:true,pointerId:1}))");page.mouse.up();d,_=export(page,'cancel_brush');check(task(d,case2,0)['selected_pixels']==0,'pointercancel restores exact pre-brush raster')
  page.locator('#polygonTool').click()
  for x,y in [(10.25,10.25),(40.25,10.25),(10.25,40.25)]:click_native(page,x,y)
  page.locator('#finishPolygon').click();yy,xx=np.indices((192,320));poly=((xx+.5>=10.25)&(yy+.5>=10.25)&(xx+yy+1<50.5)).astype(np.uint8);d,_=export(page,'finished_polygon');check(np.array_equal(raster(task(d,case2,0)),poly),'finished polygon uses exact native pixel centers')
  page.locator('#markReviewed').click();d,_=export(page,'marked_reviewed');check(task(d,case2,0)['status']=='reviewed' and task(d,case2,0)['confirmation'],'explicit synthetic reviewed transition records confirmation')
  rectangle(page,70,80,75,85);d,_=export(page,'reviewed_then_edited');t=task(d,case2,0);check(t['status']=='draft' and t['reviewed_at'] is None and t['reviewer_name'] is None and t['confirmation'] is False,'editing reviewed region resets draft and review metadata')
  page.screenshot(path=str(out/f'drawn_{a.attempt}_1440.png'),full_page=True)
  final,finalpath=export(page,'DRAWN_SYNTHETIC_RETURN');print(json.dumps({'browser_generated_return':str(finalpath),'checks_so_far':len(report['checks'])}),flush=True)
  page.reload();ready(page);restored,_=export(page,'restored');check(normalized(restored)==normalized(final),'autosave restore retains exact tasks/preferences/notes')
  policy['accept']=False;n=len(dialogs);page.locator('#importFile').set_input_files(str(blankpath));page.wait_for_timeout(150);check(len(dialogs)==n+1,'restored annotations require import replacement confirmation');kept,_=export(page,'declined_replace');check(normalized(kept)==normalized(final),'declining replacement preserves restored work');policy['accept']=True
  second=browser.new_context(viewport={'width':1440,'height':1100},accept_downloads=True);q=second.new_page();q.on('dialog',lambda d:d.accept());q.on('pageerror',lambda e:report['page_errors'].append(str(e)));q.goto(html.as_uri());ready(q);import_file(q,finalpath);roundtrip,roundpath=export(q,'ROUNDTRIP_SYNTHETIC_RETURN');check(normalized(roundtrip)==normalized(final),'fresh-browser import/export preserves every field except export timestamp')
  malformed=[]
  wrong=copy.deepcopy(final);wrong['pack_id']='WRONG_PACK';malformed.append(('wrong_pack',json.dumps(wrong)))
  wrong=copy.deepcopy(final);wrong['tasks'][0]['mask_rle']['counts']=[61439];malformed.append(('short_rle',json.dumps(wrong)))
  wrong=copy.deepcopy(final);wrong['tasks'][0]['image_sha256']='f'*64;malformed.append(('wrong_image',json.dumps(wrong)))
  wrong=copy.deepcopy(final);wrong['tasks']=wrong['tasks'][:-1];malformed.append(('missing_task',json.dumps(wrong)))
  malformed.append(('duplicate_key','{"kind":"wrong",'+json.dumps(final)[1:]))
  malformed.append(('broken_json','{"tasks":['))
  for label,raw in malformed:
   path=tmp/f'BAD_{label}.json';path.write_text(raw);import_file(q,path,'Import rejected:');after,_=export(q,'after_rejected_'+label);check(normalized(after)==normalized(final),'malformed '+label+' rejected atomically')
  check(not report['page_errors'],'no browser JavaScript exceptions');check(not report['external_requests'],'offline file:// editor makes no external requests');check(sha(html)==a.expected_sha,'tested HTML remained unchanged')
  report.update(status='passed',final_synthetic_return=str(finalpath),roundtrip_synthetic_return=str(roundpath),checks_passed=len(report['checks']),dialogs=dialogs,html_bytes=html.stat().st_size);second.close();context.close();browser.close()
except BaseException as error:
 report.update(status='failed',error=str(error),traceback=traceback.format_exc());print(json.dumps({'status':'failed','error':str(error)}),flush=True)
finally:
 report['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();path=out/f'browser_test_{a.attempt}.json'
 with path.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ('checks','downloads','traceback')},indent=2),flush=True)
raise SystemExit(0 if report['status']=='passed' else 1)
