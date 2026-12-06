"""Build the English PDF, HTML and Markdown from saved-result evidence only."""
from pathlib import Path
import html
import importlib.util
import json
import re
import sys

import pandas as pd
import markdown
from bs4 import BeautifulSoup, NavigableString, Tag
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer, PageBreak, KeepTogether, HRFlowable

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'report'))
from content import build_pages


def inline(node):
    out=[]
    for c in node.children:
        if isinstance(c,NavigableString):out.append(html.escape(str(c)))
        elif isinstance(c,Tag):
            if c.name in ['strong','b']:out.append('<b>'+inline(c)+'</b>')
            elif c.name in ['em','i']:out.append('<i>'+inline(c)+'</i>')
            elif c.name=='code':out.append('<font face="Mono" size="8">'+inline(c)+'</font>')
            elif c.name=='br':out.append('<br/>')
            elif c.name=='a':out.append('<font color="#235789">'+inline(c)+'</font>')
            else:out.append(inline(c))
    return ''.join(out)


def rich(text):
    soup=BeautifulSoup(markdown.markdown(text),'html.parser')
    return '<br/>'.join(inline(p) for p in soup.find_all(recursive=False))


def register_fonts():
    candidates=[Path('/usr/share/fonts/truetype/dejavu'),Path('/usr/local/share/fonts'),Path.home()/'.fonts']
    # Matplotlib bundles DejaVu Sans on all supported platforms.
    import matplotlib
    candidates.append(Path(matplotlib.get_data_path())/'fonts/ttf')
    for directory in candidates:
        if (directory/'DejaVuSans.ttf').is_file():
            for name,file in [('Sans','DejaVuSans.ttf'),('Sans-Bold','DejaVuSans-Bold.ttf'),('Mono','DejaVuSansMono.ttf')]:
                pdfmetrics.registerFont(TTFont(name,str(directory/file)))
            italic=directory/'DejaVuSans-Oblique.ttf'
            pdfmetrics.registerFont(TTFont('Sans-Italic',str(italic if italic.exists() else directory/'DejaVuSans.ttf')))
            pdfmetrics.registerFontFamily('Sans',normal='Sans',bold='Sans-Bold',italic='Sans-Italic',boldItalic='Sans-Bold')
            return
    raise RuntimeError('DejaVu Sans fonts not found; install matplotlib or the DejaVu font family.')


def main():
    facts=json.loads((ROOT/'report/validation/verified_metrics.json').read_text())
    pages=build_pages(facts,lambda name:pd.read_csv(ROOT/'results'/name))
    register_fonts()
    navy=colors.HexColor('#16324f');teal=colors.HexColor('#178577');muted=colors.HexColor('#59697a')
    width=A4[0]-88
    styles={
        'body':ParagraphStyle('Body',fontName='Sans',fontSize=9.3,leading=13.2,spaceAfter=7,textColor=navy),
        'title':ParagraphStyle('Title',fontName='Sans-Bold',fontSize=23,leading=29,spaceAfter=7,textColor=navy),
        'cover':ParagraphStyle('Cover',fontName='Sans-Bold',fontSize=29,leading=35,spaceAfter=9,textColor=navy),
        'subtitle':ParagraphStyle('Subtitle',fontName='Sans',fontSize=10.4,leading=15,spaceAfter=11,textColor=muted),
        'eyebrow':ParagraphStyle('Eyebrow',fontName='Sans-Bold',fontSize=8,leading=11,spaceAfter=7,textColor=teal),
        'cell':ParagraphStyle('Cell',fontName='Sans',fontSize=8.2,leading=11,textColor=navy),
        'th':ParagraphStyle('TH',fontName='Sans-Bold',fontSize=8.1,leading=11,textColor=colors.white),
        'caption':ParagraphStyle('Caption',fontName='Sans',fontSize=8,leading=11,spaceBefore=4,spaceAfter=8,textColor=muted),
        'source':ParagraphStyle('Source',fontName='Sans',fontSize=7.1,leading=10,spaceAfter=3,textColor=muted,splitLongWords=True),
        'note':ParagraphStyle('Note',fontName='Sans',fontSize=8.6,leading=12.2,textColor=navy,spaceAfter=0)
    }
    story=[];md=[];html_pages=[]
    for idx,page in enumerate(pages):
        if idx:story.append(PageBreak());md.append('\n<!-- page -->\n')
        story.append(Paragraph(page['section'],styles['eyebrow']))
        story.append(Paragraph(page['title'],styles['cover'] if idx==0 else styles['title']))
        story.append(Paragraph(page['subtitle'],styles['subtitle']))
        story.append(HRFlowable(width='100%',thickness=1,color=colors.HexColor('#dce5ed'),spaceAfter=12))
        md.extend([('# ' if idx==0 else '## ')+page['title'],'',page['subtitle'],''])
        hp=[f'<section class="page"><div class="eyebrow">{html.escape(page["section"])}</div><h1>{html.escape(page["title"])}</h1><p class="subtitle">{html.escape(page["subtitle"])}</p>']
        for block in page['blocks']:
            kind=block['type']
            if kind=='text':
                story.append(Paragraph(rich(block['text']),styles['body']))
                md.extend([block['text'],'']);hp.append(markdown.markdown(block['text']))
            elif kind=='note':
                t=Table([[Paragraph(rich(block['text']),styles['note'])]],colWidths=[width])
                t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#eef5f6')),('LINEBEFORE',(0,0),(0,-1),2,teal),('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),9),('LEFTPADDING',(0,0),(-1,-1),11),('RIGHTPADDING',(0,0),(-1,-1),11)]))
                story.extend([t,Spacer(1,10)])
                md.extend(['> '+block['text'].replace('\n','\n> '),'']);hp.append('<aside>'+markdown.markdown(block['text'])+'</aside>')
            elif kind=='table':
                cells=[[Paragraph(html.escape(str(x)),styles['th']) for x in block['headers']]]
                cells.extend([[Paragraph(html.escape(str(x)),styles['cell']) for x in row] for row in block['rows']])
                widths=block.get('widths') or [1/len(block['headers'])]*len(block['headers'])
                t=Table(cells,colWidths=[width*x for x in widths],repeatRows=1,hAlign='LEFT')
                t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f2f5f8')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.5,navy),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#dce5ed'))]))
                story.extend([t,Spacer(1,9)])
                mt=['| '+' | '.join(block['headers'])+' |','| '+' | '.join(['---']*len(block['headers']))+' |']
                mt.extend('| '+' | '.join(map(str,row))+' |' for row in block['rows']);md.extend(mt+[''])
                hp.append(markdown.markdown('\n'.join(mt),extensions=['tables']))
            elif kind=='figure':
                p=ROOT/'report/figures'/(block['name']+'.png')
                with PILImage.open(p) as im:iw,ih=im.size
                h=min(width*ih/iw,195)
                fw=h*iw/ih
                story.append(KeepTogether([Image(str(p),width=fw,height=h),Paragraph(html.escape(block['caption']),styles['caption'])]))
                md.extend([f'![{block["caption"]}](report/figures/{block["name"]}.png)','',block['caption'],''])
                hp.append(f'<figure><img src="figures/{block["name"]}.png" alt="{html.escape(block["caption"])}"><figcaption>{html.escape(block["caption"])}</figcaption></figure>')
            elif kind=='source':
                label='Evidence: '+'; '.join(block['paths'])
                story.append(Paragraph(html.escape(label),styles['source']))
                md.extend(['**Evidence:** '+', '.join(f'[{p}]({p})' for p in block['paths']), ''])
                hp.append('<p class="source">Evidence: '+', '.join(f'<a href="../{html.escape(p)}">{html.escape(p)}</a>' for p in block['paths'])+'</p>')
        hp.append('</section>');html_pages.append('\n'.join(hp))
    (ROOT/'PHASE2_REPORT.md').write_text('\n'.join(md)+'\n')
    css='''body{margin:0;background:#e9eef2;color:#16324f;font-family:Arial,sans-serif;font-size:15px;line-height:1.55}.page{box-sizing:border-box;max-width:900px;margin:26px auto;background:white;padding:55px 64px;box-shadow:0 3px 20px #16324f12}.eyebrow{font-weight:bold;font-size:12px;letter-spacing:1.5px;color:#178577}h1{font-size:30px;line-height:1.18;margin:10px 0}.subtitle{color:#59697a;border-bottom:1px solid #dce5ed;padding-bottom:20px}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}th,td{text-align:left;padding:10px;vertical-align:top}th{background:#16324f;color:white}tr:nth-child(even){background:#f2f5f8}figure{margin:22px 0}img{width:100%;height:auto}figcaption,.source{font-size:12px;color:#59697a}.source{overflow-wrap:anywhere}aside{background:#eef5f6;padding:12px 18px;border-left:3px solid #178577;margin:15px 0}aside p{margin:0}a{color:#235789}code{font-size:12px;overflow-wrap:anywhere}@media print{body{background:white}.page{margin:0;padding:0;box-shadow:none;page-break-after:always}figure,table,aside{break-inside:avoid}@page{size:A4;margin:18mm}}'''
    (ROOT/'report/research_report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>DAG runtime prediction - Armin Mahmudi Nezhad</title><style>'+css+'</style><body>'+'\n'.join(html_pages)+'</body></html>')
    def decoration(canvas,doc):
        canvas.saveState();canvas.setFillColor(muted);canvas.setFont('Sans',7)
        canvas.drawString(44,A4[1]-28,'DAG RUNTIME PREDICTION  /  RESEARCH PROJECT REPORT')
        canvas.setStrokeColor(colors.HexColor('#dce5ed'));canvas.line(44,40,A4[0]-44,40)
        canvas.drawString(44,27,'Armin Mahmudi Nezhad  |  Revised 6 December 2026')
        canvas.drawRightString(A4[0]-44,27,str(doc.page));canvas.restoreState()
    doc=SimpleDocTemplate(str(ROOT/'PHASE2_REPORT.pdf'),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=49,bottomMargin=52,
                          title='Probabilistic runtime prediction for DAGs',author='Armin Mahmudi Nezhad',subject='A course-project research report based on saved experimental outputs')
    doc.build(story,onFirstPage=decoration,onLaterPages=decoration)
    print(f'Built shared-source PDF, HTML and Markdown: {len(pages)} planned pages.')


if __name__=='__main__':main()
