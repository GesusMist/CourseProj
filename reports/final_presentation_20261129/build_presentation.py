#!/usr/bin/env python3
"""Render editable standard-OOXML PPTX and matching PDF from slides.json.
Only writes beside this script. Requires matplotlib, numpy, Pillow; no GPU.
Text/shape editing is supported in PowerPoint; plots retain CSV/Python sources.
"""
from pathlib import Path
import datetime, hashlib, json, posixpath, zipfile
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

HERE=Path(__file__).resolve().parent
W,H=13.333333,7.5
EMU=914400
BG='F8F7F3'; INK='172B3A'; MUTED='526575'
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
HEADER='<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def declarations():return ' '.join('xmlns:'+k+'="'+v+'"' for k,v in NS.items())
def rels(rows):return HEADER+'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join('<Relationship Id="%s" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/%s" Target="%s"/>'%(a,b,escape(c)) for a,b,c in rows)+'</Relationships>'
def group():return '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
def xfrm(s):return '<a:xfrm><a:off x="%d" y="%d"/><a:ext cx="%d" cy="%d"/></a:xfrm>'%tuple(round(float(s[k])*EMU) for k in ('x','y','w','h'))
def text_xml(text,size,color,bold=False,align='left'):
    paragraphs=[]
    for line in text.split('\n'):
        paragraphs.append('<a:p><a:pPr algn="%s"><a:lnSpc><a:spcPct val="112000"/></a:lnSpc><a:spcBef><a:spcPts val="0"/></a:spcBef><a:spcAft><a:spcPts val="0"/></a:spcAft></a:pPr><a:r><a:rPr lang="en-US" sz="%d" b="%d"><a:solidFill><a:srgbClr val="%s"/></a:solidFill><a:latin typeface="DejaVu Sans"/></a:rPr><a:t xml:space="preserve">%s</a:t></a:r><a:endParaRPr lang="en-US" sz="%d"/></a:p>'%({'left':'l','center':'ctr','right':'r'}[align],round(size*100),int(bold),color,escape(line),round(size*100)))
    return '<p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="t"/><a:lstStyle/>'+''.join(paragraphs)+'</p:txBody>'
def shape_xml(s,i):
    fill='<a:solidFill><a:srgbClr val="'+s['fill']+'"/></a:solidFill>' if s.get('fill') else '<a:noFill/>'
    line='<a:ln w="%d"><a:solidFill><a:srgbClr val="%s"/></a:solidFill></a:ln>'%(round(s.get('lw',1)*12700),s['stroke']) if s.get('stroke') else '<a:ln><a:noFill/></a:ln>'
    geom='roundRect' if s.get('round') else 'rect'
    return '<p:sp><p:nvSpPr><p:cNvPr id="%d" name="%s"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>%s<a:prstGeom prst="%s"><a:avLst/></a:prstGeom>%s%s</p:spPr>%s</p:sp>'%(i,escape(s.get('name','Editable text' if s['type']=='text' else 'Editable shape')),xfrm(s),geom,fill,line,text_xml(s['text'],s['size'],s.get('color',INK),s.get('bold',False),s.get('align','left')) if s.get('text') is not None else '')
def pic_xml(s,i,rid):return '<p:pic><p:nvPicPr><p:cNvPr id="%d" name="%s" descr="%s"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>%s<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:ln><a:noFill/></a:ln></p:spPr></p:pic>'%(i,escape(Path(s['path']).name),escape(s.get('alt','')),rid,xfrm(s))
def theme_xml():
    colors={'dk1':INK,'lt1':'FFFFFF','dk2':'253C4B','lt2':BG,'accent1':'007F82','accent2':'DA8B27','accent3':'6952A3','accent4':'4F788F','accent5':'AF5862','accent6':'8B9B71','hlink':'007F82','folHlink':'6952A3'}
    solid='<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    return HEADER+'<a:theme xmlns:a="'+NS['a']+'" name="Evidence"><a:themeElements><a:clrScheme name="Evidence">'+''.join('<a:'+k+'><a:srgbClr val="'+v+'"/></a:'+k+'>' for k,v in colors.items())+'</a:clrScheme><a:fontScheme name="DejaVu"><a:majorFont><a:latin typeface="DejaVu Sans"/><a:ea typeface=""/><a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="DejaVu Sans"/><a:ea typeface=""/><a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="Simple"><a:fillStyleLst>'+solid*3+'</a:fillStyleLst><a:lnStyleLst>'+('<a:ln w="9525">'+solid+'<a:prstDash val="solid"/></a:ln>')*3+'</a:lnStyleLst><a:effectStyleLst>'+('<a:effectStyle><a:effectLst/></a:effectStyle>')*3+'</a:effectStyleLst><a:bgFillStyleLst>'+solid*3+'</a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>'
def build_pptx(slides,out):
    parts={}; ct=[]
    def put(name,data,content_type=None):
        assert name not in parts,name
        parts[name]=data.encode() if isinstance(data,str) else data
        if content_type:ct.append((name,content_type))
    presct='application/vnd.openxmlformats-officedocument.presentationml.'
    put('ppt/theme/theme1.xml',theme_xml(),'application/vnd.openxmlformats-officedocument.theme+xml')
    clr='<p:clrMap accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" bg1="lt1" bg2="lt2" folHlink="folHlink" hlink="hlink" tx1="dk1" tx2="dk2"/>'
    put('ppt/slideMasters/slideMaster1.xml',HEADER+'<p:sldMaster '+declarations()+'><p:cSld><p:spTree>'+group()+'</p:spTree></p:cSld>'+clr+'<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>',presct+'slideMaster+xml')
    put('ppt/slideMasters/_rels/slideMaster1.xml.rels',rels([('rId1','slideLayout','../slideLayouts/slideLayout1.xml'),('rId2','theme','../theme/theme1.xml')]))
    put('ppt/slideLayouts/slideLayout1.xml',HEADER+'<p:sldLayout '+declarations()+' type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>'+group()+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>',presct+'slideLayout+xml')
    put('ppt/slideLayouts/_rels/slideLayout1.xml.rels',rels([('rId1','slideMaster','../slideMasters/slideMaster1.xml')]))
    put('ppt/notesMasters/notesMaster1.xml',HEADER+'<p:notesMaster '+declarations()+'><p:cSld><p:spTree>'+group()+'</p:spTree></p:cSld>'+clr+'<p:notesStyle/></p:notesMaster>',presct+'notesMaster+xml')
    put('ppt/notesMasters/_rels/notesMaster1.xml.rels',rels([('rId1','theme','../theme/theme1.xml')]))
    for n,slide in enumerate(slides,1):
        rows=[('rId1','slideLayout','../slideLayouts/slideLayout1.xml'),('rId2','notesSlide','../notesSlides/notesSlide%d.xml'%n)]; xml=[]
        for i,s in enumerate(slide['objects'],2):
            if s['type']=='image':
                rid='rId%d'%(len(rows)+1);media='slide%d_image%d.png'%(n,i);rows.append((rid,'image','../media/'+media));put('ppt/media/'+media,(HERE/s['path']).read_bytes());xml.append(pic_xml(s,i,rid))
            else:xml.append(shape_xml(s,i))
        put('ppt/slides/slide%d.xml'%n,HEADER+'<p:sld '+declarations()+'><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="'+slide.get('background',BG)+'"/></a:solidFill><a:effectLst/></p:bgPr></p:bg><p:spTree>'+group()+''.join(xml)+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>',presct+'slide+xml')
        put('ppt/slides/_rels/slide%d.xml.rels'%n,rels(rows))
        note=slide.get('notes','')+'\n\nEvidence: '+'; '.join(slide.get('sources',[]))
        body='<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/>'+text_xml(note,12,INK)+'</p:sp>'
        put('ppt/notesSlides/notesSlide%d.xml'%n,HEADER+'<p:notes '+declarations()+'><p:cSld><p:spTree>'+group()+body+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>',presct+'notesSlide+xml')
        put('ppt/notesSlides/_rels/notesSlide%d.xml.rels'%n,rels([('rId1','notesMaster','../notesMasters/notesMaster1.xml'),('rId2','slide','../slides/slide%d.xml'%n)]))
    pres=HEADER+'<p:presentation '+declarations()+'><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId2"/></p:notesMasterIdLst><p:sldIdLst>'+''.join('<p:sldId id="%d" r:id="rId%d"/>'%(255+n,n+2) for n in range(1,len(slides)+1))+'</p:sldIdLst><p:sldSz cx="12192000" cy="6858000" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>'
    put('ppt/presentation.xml',pres,presct+'presentation.main+xml')
    put('ppt/_rels/presentation.xml.rels',rels([('rId1','slideMaster','slideMasters/slideMaster1.xml'),('rId2','notesMaster','notesMasters/notesMaster1.xml')]+[('rId%d'%(n+2),'slide','slides/slide%d.xml'%n) for n in range(1,len(slides)+1)]))
    now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    put('docProps/core.xml',HEADER+'<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>Training-Free Causal Guidance: evidence review draft</dc:title><dc:creator>Shi Gu</dc:creator><dc:description>AI-assisted author-review draft; no coursework submission. Nine main slides plus backup.</dc:description><dcterms:created xsi:type="dcterms:W3CDTF">'+now+'</dcterms:created></cp:coreProperties>','application/vnd.openxmlformats-package.core-properties+xml')
    put('docProps/app.xml',HEADER+'<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>Project presentation builder</Application><PresentationFormat>On-screen Show (16:9)</PresentationFormat><Slides>'+str(len(slides))+'</Slides><Notes>'+str(len(slides))+'</Notes></Properties>','application/vnd.openxmlformats-officedocument.extended-properties+xml')
    put('_rels/.rels',HEADER+'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="'+NS['r']+'/officeDocument" Target="ppt/presentation.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/><Relationship Id="rId3" Type="'+NS['r']+'/extended-properties" Target="docProps/app.xml"/></Relationships>')
    put('[Content_Types].xml',HEADER+'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'+''.join('<Override PartName="/'+name+'" ContentType="'+kind+'"/>' for name,kind in ct)+'</Types>')
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in parts.items():z.writestr(name,data)
    # Validate every XML and package relationship without an office application.
    with zipfile.ZipFile(out) as z:
        names=set(z.namelist());assert len(names)==len(z.namelist());assert z.testzip() is None
        for name in names:
            if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
            if name.endswith('.rels'):
                base='' if name=='_rels/.rels' else posixpath.dirname(posixpath.dirname(name))
                for rel in ET.fromstring(z.read(name)):
                    target=posixpath.normpath(posixpath.join(base,rel.attrib['Target']));assert target in names,(name,target)
    return {'parts':len(parts),'slides':len(slides),'speaker_notes':len(slides),'all_xml_parsed':True,'relationships_resolved':True,'zip_crc_verified':True,'office_application_open_test':False}

def render(slides):
    (HERE/'slides').mkdir(exist_ok=True);checks=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    with PdfPages(HERE/'final_presentation.pdf',metadata={'Title':'Training-Free Causal Guidance — author-review draft','Author':'Shi Gu','Subject':'Verified development evidence; AI-assisted presentation draft'}) as pdf:
        for n,slide in enumerate(slides,1):
            fig=plt.figure(figsize=(W,H),dpi=144,facecolor='#'+slide.get('background',BG));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,W);ax.set_ylim(H,0);ax.set_axis_off();texts=[]
            for s in slide['objects']:
                x,y,w,h=[s[k] for k in ('x','y','w','h')]
                assert x>=0 and y>=0 and x+w<=W+.001 and y+h<=H+.001,(n,s)
                if s['type']=='image':ax.imshow(Image.open(HERE/s['path']),extent=(x,x+w,y+h,y),aspect='auto',interpolation='lanczos')
                elif s['type']=='rect':
                    patch=(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.08') if s.get('round') else Rectangle((x,y),w,h))
                    patch.set_facecolor('#'+s['fill'] if s.get('fill') else 'none');patch.set_edgecolor('#'+s['stroke'] if s.get('stroke') else 'none');patch.set_linewidth(s.get('lw',1));ax.add_patch(patch)
                if 'text' in s:
                    align=s.get('align','left');tx=x if align=='left' else x+w/2 if align=='center' else x+w
                    t=ax.text(tx,y,s['text'],va='top',ha=align,fontsize=s['size'],color='#'+s.get('color',INK),weight='bold' if s.get('bold') else 'normal',linespacing=1.12)
                    texts.append((s,t))
            fig.canvas.draw();renderer=fig.canvas.get_renderer();issues=[]
            for s,t in texts:
                bb=t.get_window_extent(renderer).transformed(ax.transData.inverted());actualw=abs(bb.x1-bb.x0);actualh=abs(bb.y1-bb.y0)
                if actualw>s['w']+.06 or actualh>s['h']+.06:issues.append({'text':s['text'],'actual_inches':[actualw,actualh],'box_inches':[s['w'],s['h']]})
            checks.append({'slide':n,'text_overflow':issues});pdf.savefig(fig);fig.savefig(HERE/'slides'/('slide_%02d.png'%n),dpi=144);plt.close(fig)
    assert not any(x['text_overflow'] for x in checks),json.dumps([x for x in checks if x['text_overflow']],indent=2)
    return checks

def main():
    source=HERE/'slides.json';before=sha(source);deck=json.loads(source.read_text());slides=deck['slides'];assert sum(not x.get('backup',False) for x in slides)==9
    checks=render(slides);pptx=build_pptx(slides,HERE/'final_presentation.pptx');assert sha(source)==before
    notes=['# Speaker notes — author-review draft\n','Assumed talk: 8–10 minutes. First nine slides are the talk; remaining slides are backup.\n']
    for n,s in enumerate(slides,1):notes.extend(['## '+str(n)+'. '+s['title']+'\n',s.get('notes','')+'\n','Evidence: '+', '.join(s.get('sources',[]))+'\n'])
    (HERE/'speaker_notes.md').write_text('\n'.join(notes))
    write_json(HERE/'build_validation.json',{'status':'passed','source_sha256':before,'source_unchanged':True,'slides':len(slides),'main_slides':9,'author_review':'unreviewed','course_submission':False,'pptx':pptx,'pdf_text_box_checks':checks,'outputs':{name:{'sha256':sha(HERE/name),'bytes':(HERE/name).stat().st_size} for name in ['final_presentation.pdf','final_presentation.pptx','speaker_notes.md']}})
    print(json.dumps({'status':'built','slides':len(slides),'pptx':str(HERE/'final_presentation.pptx'),'pdf':str(HERE/'final_presentation.pdf')},indent=2))
if __name__=='__main__':main()
