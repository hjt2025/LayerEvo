"""Build an editable SVG and matching vector PDF from verified episode excerpts."""
from pathlib import Path
from html import escape
import json
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
FONTDIR=Path(__file__).resolve().parents[1]/"figures/fonts"
for name,file in [("CaseSans","LiberationSans-Regular.ttf"),("CaseBold","LiberationSans-Bold.ttf"),("CaseMono","LiberationMono-Regular.ttf")]:
    pdfmetrics.registerFont(TTFont(name,str(FONTDIR/file)))
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/out'
e=json.loads((OUT/'alfworld_case_evidence.json').read_text())
W,H=800,386
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">', '<title>ALFWorld: put a clean bowl in cabinet</title>', '<desc>Three logged attempts: no skill fails at 50 steps, L1 fails at 50 steps, L1 plus L3 succeeds at 8 steps.</desc>']
c=canvas.Canvas(str(OUT/'alfworld_case.pdf'),pagesize=(W,H))
c.setTitle('ALFWorld logged case: put a clean bowl in cabinet')
def rect(x,y,w,h,fill,stroke='#cbd5e1',r=7):
 svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}"/>')
 c.setFillColor(HexColor(fill));c.setStrokeColor(HexColor(stroke));c.roundRect(x,H-y-h,w,h,r,stroke=1,fill=1)
def text(x,y,s,size=13,color='#0f172a',bold=False,mono=False):
 font='CaseMono' if mono else ('CaseBold' if bold else 'CaseSans')
 family='monospace' if mono else 'Liberation Sans, Arial, sans-serif'
 svg.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" fill="{color}" font-weight="{"bold" if bold else "normal"}">{escape(s)}</text>')
 c.setFillColor(HexColor(color));c.setFont(font,size);c.drawString(x,H-y,s)
def line(x,y,x2,y2,color='#cbd5e1'):
 svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" fill="none"/>');c.setStrokeColor(HexColor(color));c.line(x,H-y,x2,H-y2)
def act(label,step,expected):
 a=e['runs'][label]['task']['attempt']['actions'][step-1]
 assert a['action']==expected,(label,step,a['action'])
 return f'{step:02d}  '+expected
rect(0,0,W,H,'#ffffff','#ffffff',0)
rect(8,8,784,48,'#f0f9ff','#7dd3fc')
text(22,30,'ALFWorld  |  Put a clean bowl in cabinet',17,bold=True)
text(22,48,'Same held-out task and initial state  /  Original step indices; omitted steps are not renumbered',12,'#475569')
cols=[(8,'No skill','base','#f8fafc','#cbd5e1','#334155'),(273,'L1: persistent skill','l1','#eff6ff','#93c5fd','#2563eb'),(538,'L1 + L3: fixed-skill GRPO','rl','#f5f3ff','#c4b5fd','#7c3aed')]
for x,title,label,bg,bd,ac in cols:
 rect(x,67,254,274,bg,bd)
 text(x+12,91,title,15,ac,True)
 text(x+12,110,'Recall disabled',12,'#64748b')
 line(x+12,119,x+242,119,bd)
 if label=='base':
  rows=[(140,act(label,4,'go to cabinet 1')),(160,act(label,5,'take bowl 1 from cabinet 1')),(182,'   ... no cleaning action ...'),(204,act(label,8,'move bowl 1 to cabinet 1'))]
  for y,s in rows:text(x+12,y,s,12,mono=True)
  text(x+12,226,'Bowl returned without cleaning.',12,'#dc2626')
  text(x+12,246,'09-50  Repeated checks; no success',12,'#475569')
 elif label=='l1':
  rows=[(140,act(label,6,'take bowl 1 from cabinet 1')),(160,act(label,7,'go to sinkbasin 1')),(181,'08  clean bowl 1 with'),(196,'    sinkbasin 1'),(217,act(label,10,'move bowl 1 to cabinet 6'))]
  assert e['runs'][label]['task']['attempt']['actions'][7]['action']=='clean bowl 1 with sinkbasin 1'
  for y,s in rows:text(x+12,y,s,12,mono=True)
  text(x+12,238,'Feedback: Nothing happens.',12,'#dc2626')
  text(x+12,259,'Still at sink; bowl not placed.',12,'#475569')
 else:
  rows=[(140,act(label,3,'take bowl 1 from cabinet 1')),(160,act(label,4,'go to sinkbasin 1')),(181,'05  clean bowl 1 with'),(196,'    sinkbasin 1'),(218,act(label,7,'go to cabinet 1')),(238,act(label,8,'move bowl 1 to cabinet 1'))]
  assert e['runs'][label]['task']['attempt']['actions'][4]['action']=='clean bowl 1 with sinkbasin 1'
  for y,s in rows:text(x+12,y,s,12,mono=True)
  text(x+12,259,'Feedback: bowl moved to cabinet.',12,'#059669')
 result=e['runs'][label]['task']['result'];ok=result['passed'];color='#059669' if ok else '#dc2626'
 rect(x+10,279,234,51,'#ecfdf5' if ok else '#fef2f2','#6ee7b7' if ok else '#fca5a5',5)
 text(x+21,299,('SUCCESS' if ok else 'FAILURE')+f"  |  {result['env_steps']} steps",14,color,True)
 text(x+21,318,f"{result['format_errors']} format errors"+('  |  limit reached' if not ok else ''),12,color)
text(12,363,'L1 and L1+L3: identical skill text, base prompt, sampling seed, and 50-step limit.',13,'#334155')
text(12,381,'All 134 paired tasks: 26 recovered, 10 regressed; successes increase from 64 to 80.',13,'#334155')
svg.append('</svg>');(OUT/'alfworld_case.svg').write_text('\n'.join(svg))
c.showPage();c.save()
print('Built verified SVG and vector PDF')
