"""Package existing verified review videos for local, offline viewing."""
from pathlib import Path
import csv,datetime,hashlib,io,json,re,zipfile
ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'docs/environment/further_study_20261128/video_review.html'
OUT=ROOT/'artifacts/CS689Zhengzhong_video_review_20261130.zip'
PREFIX='CS689_video_review/'
sha=lambda data:hashlib.sha256(data).hexdigest()

def build():
    for p in [OUT,OUT.with_suffix('.json'),OUT.with_suffix('.zip.sha256')]:
        if p.exists() or p.is_symlink():raise FileExistsError(p)
    page=SOURCE.read_text(); original=SOURCE.read_bytes()
    audit_path=SOURCE.with_suffix('.json');audit=json.loads(audit_path.read_text())
    assert audit['status']=='passed' and sha(original)==audit['page_sha256']
    expected={r['path']:r['sha256'] for r in audit['media']}
    links=re.findall(r'<video\b[^>]*\bsrc="([^"]+)"',page)
    assert len(links)==len(set(links))==48
    members={};manifest=[];seen=set();units=set()
    for link in links:
        rel=link.removeprefix('../../../')
        assert link.startswith('../../../results/milestone2/') and rel in expected
        source=ROOT/rel;data=source.read_bytes();assert sha(data)==expected[rel]
        unit,method=source.parent.name.split('_seed',1)
        seed,method=method.split('_',1);unit=unit+'_seed'+seed;units.add(unit)
        if method=='M0':label='unguided'
        elif method=='B_anchor':label='anchoring'
        elif source.parent.parent.name=='strict_pilot_d50b0002ee26201b1656':label='pairing_025'
        else:
            assert method=='M2' and source.parent.parent.name=='strict_pilot_e345fbd3e50a20b3d9c4'
            label='pairing_1'
        branch,view=source.stem.split('_',1)
        assert branch in ['a','b']
        name=f"media/{unit}_{label}_{'replay' if branch=='a' else 'hold'}_{view}.mp4"
        assert name not in members
        members[name]=data;page=page.replace('src="'+link+'"','src="'+name+'"')
        manifest.append({'path':name,'source':rel,'sha256':sha(data),'bytes':len(data),'case_seed':unit,'method':label,'branch':'replay' if branch=='a' else 'hold'})
        seen.add(rel)
    assert seen==set(expected) and len(units)==6
    old='Extract this study update over the original project backup before opening this local page; all media links are relative and require no network.'
    new='This standalone folder includes all 48 clips. Extract the ZIP on your own computer, then open index.html in your browser. Keep the media folder beside this page. No server or internet connection is needed. You can also open the MP4 files directly in your video player.'
    assert page.count(old)==1;page=page.replace(old,new)
    old='Complete audit: strict_weight_quarter_verification.json · SHA256 '
    new='Original study audit (preserved in the full research package): strict_weight_quarter_verification.json · SHA256 '
    assert page.count(old)==1;page=page.replace(old,new)
    instructions='''<p><strong>How to review:</strong> Open each case/seed row. The four columns are unguided, anchoring, pairing weight 0.25, and pairing weight 1. Each column contains a recorded-action replay prediction and a held-pose prediction. Watch for background flicker or drift, visible robot movement, and obvious distortions. If a difference is too subtle to judge, record “unclear” or “looks similar”; you do not need to pick a winner. The clips are short and loop. Optional notes can go in review_notes.csv.</p>'''
    assert page.count('</div><details')==1
    page=page.replace('</div><details',instructions+'</div><details',1)
    members['index.html']=page.encode()
    readme='''CS689 video review — standalone download, November 30, 2026

1. Download this ZIP to your own laptop/desktop.
2. Extract the entire ZIP (Windows: Extract All; macOS: double-click the ZIP).
3. Open CS689_video_review/index.html in your local browser.
   If it opens in an editor, use Open With and select a browser.
4. Keep index.html and the media folder together. Open the extracted file, not a preview inside the ZIP.

The folder is self-contained. You do not need the full project, Python, a web server, an HPRC browser session, or a GPU allocation.
If browser playback is unavailable, open any .mp4 in media with your local video player. Filenames identify the case, seed, method, replay/hold branch and camera.

Review all six rows: three original windows with two seeds each. Each row has four methods and two action-conditioned predictions per method. Look for background flicker/drift, visible robot movement, and obvious distortions. 'Unclear' or 'looks similar' is an acceptable observation. Optional review_notes.csv is an EMPTY notes template, not a completed human review.

Both replay and hold clips are model predictions; replay is not a recording of the real future. Metrics describe small background regions, not robot-action correctness. Small array-level differences may be invisible in these compressed clips. No motion coordinates or ratings are inferred from opening this package.

The 48 original display MP4s are copied byte-for-byte; they are not reencoded. Source paths and SHA256 values are in provenance.json. The original study remains unchanged. Only local media paths and viewing instructions were adapted in the HTML.
'''
    members['README.txt']=readme.encode()
    notes=io.StringIO(newline='');writer=csv.writer(notes)
    writer.writerow(['case_seed','background_observations','robot_motion_observations','visible_artifacts','unclear_or_similar','reviewer','review_date'])
    for unit in sorted(units):writer.writerow([unit,'','','','','',''])
    members['review_notes.csv']=notes.getvalue().encode()
    record={'kind':'standalone_video_review','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'client_date':'2026-11-30','source_html':'docs/environment/further_study_20261128/video_review.html','source_html_sha256':sha(original),'source_review_manifest_sha256':sha(audit_path.read_bytes()),'units':6,'videos':48,'video_bytes':sum(r['bytes'] for r in manifest),'video_bytes_unchanged':True,'human_review_completed':False,'media':manifest,'non_media':[{'path':n,'bytes':len(d),'sha256':sha(d)} for n,d in members.items() if not n.startswith('media/')]}
    members['provenance.json']=(json.dumps(record,indent=2)+'\n').encode()
    with zipfile.ZipFile(OUT,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in members.items():z.writestr(PREFIX+name,data)
    with zipfile.ZipFile(OUT) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(members)
        assert z.testzip() is None
        for name,data in members.items():assert z.read(PREFIX+name)==data
        linked=re.findall(r'<video\b[^>]*\bsrc="([^"]+)"',z.read(PREFIX+'index.html').decode())
        assert len(linked)==48 and all(PREFIX+n in z.namelist() for n in linked)
        assert not re.search(r'(?:src|href)="(?:https?:|/|\.\.)',page)
    assert SOURCE.read_bytes()==original
    for row in manifest:assert sha((ROOT/row['source']).read_bytes())==row['sha256']
    final={'status':'passed','archive':OUT.name,'archive_bytes':OUT.stat().st_size,'archive_sha256':sha(OUT.read_bytes()),'members':len(members),'all_members_verified':True,'all_48_original_media_hashes_match':True,'all_local_media_links_resolve':True,'original_sources_unchanged':True,'html_browser_render_tested':False,'video_reencoding':False,'units':6,'videos':48,'builder_sha256':sha(Path(__file__).read_bytes())}
    with OUT.with_suffix('.json').open('x') as f:json.dump(final,f,indent=2);f.write('\n')
    with OUT.with_suffix('.zip.sha256').open('x') as f:f.write(final['archive_sha256']+'  '+OUT.name+'\n')
    print(json.dumps(final,indent=2))

if __name__=='__main__':build()
