from pathlib import Path
import json
from reportlab.graphics.shapes import Drawing, String, Rect, Line
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics import renderPDF
from reportlab.lib.colors import HexColor
import pymupdf
P=Path(__file__).resolve().parent
R=json.loads((P/'analysis.json').read_text())
M=R['all_metrics']['models']
MODELS=['GROW','e4','ec0']
COLORS=[HexColor('#8A96A3'),HexColor('#2674B4'),HexColor('#D76135')]
INK=HexColor('#203040');GRID=HexColor('#DDE3E8')
d=Drawing(1300,850)
d.add(Rect(0,0,1300,850,fillColor=HexColor('#FFFFFF'),strokeColor=None))
def text(x,y,s,size=11,color=INK,bold=False,anchor='start'):
 d.add(String(x,y,s,fontName='Helvetica-Bold' if bold else 'Helvetica',fontSize=size,fillColor=color,textAnchor=anchor))
def bars(x,y,w,h,labels,values):
 b=VerticalBarChart();b.x=x;b.y=y;b.width=w;b.height=h;b.data=values;b.categoryAxis.categoryNames=labels
 b.valueAxis.valueMin=0;b.valueAxis.valueMax=100;b.valueAxis.valueStep=20;b.valueAxis.labels.fontSize=10
 b.valueAxis.visibleGrid=True;b.valueAxis.gridStrokeColor=GRID;b.valueAxis.strokeColor=GRID;b.categoryAxis.strokeColor=GRID
 b.categoryAxis.labels.fontSize=10;b.categoryAxis.labels.dy=-5;b.bars.strokeColor=None;b.groupSpacing=14;b.barSpacing=3
 for i,color in enumerate(COLORS):b.bars[i].fillColor=color
 d.add(b)
text(50,810,'OpenHA All completed: GROW / e4 / ec0',23,bold=True)
text(50,786,'798 official records, 788 task names, 3 trials per record; common invalid mask; 600 action-step budget',12)
text(50,765,'All 7,182 result identities and terminal states checked; 24 result-file hashes passed; previous analysis reproduced.',11)
for i,(name,color) in enumerate(zip(MODELS,COLORS)):
 xx=960+i*100;d.add(Rect(xx,788,12,9,fillColor=color,strokeColor=None));text(xx+18,790,name)
text(65,724,'A  Final success rates (%)',15,bold=True)
values=[]
for m in MODELS:
 a=M[m]['all'];values.append([100*a['groups'][g]['ASR'] for g in ['collection','gui','combat']]+[100*a['macro_ASR'],100*a['overall']['ASR']])
bars(75,485,535,210,['Mining','GUI','Combat','3-class macro','All records'],values)
text(75,447,'ec0 - e4: macro +5.12 pp [2.04, 8.12]; all records +7.54 pp [5.38, 9.71]',10)
text(710,724,'B  Where ec0 improves over e4',15,bold=True)
def xp(v):return 825+(v+7)/74*360
for tick in [0,20,40,60]:
 xx=xp(tick);d.add(Line(xx,484,xx,694,strokeColor=GRID,strokeWidth=.7));text(xx,469,str(tick),10,anchor='middle')
for i,(fam,name) in enumerate(zip(['mine','craft3x3','craft2x2','smelt','kill'],['Mining','Craft 3x3','Craft 2x2','Smelting','Combat'])):
 y=675-i*40;r=R['families'][fam]['ec0_minus_e4'];delta=r['ASR_difference']*100;lo,hi=[v*100 for v in r['ci95']]
 text(710,y-4,name);color=COLORS[2] if lo>0 else COLORS[0]
 d.add(Line(xp(lo),y,xp(hi),y,strokeColor=color,strokeWidth=2))
 for v in [lo,hi]:d.add(Line(xp(v),y-4,xp(v),y+4,strokeColor=color,strokeWidth=1))
 d.add(Rect(xp(delta)-4,y-4,8,8,fillColor=color,strokeColor=None));text(1200,y-4,f'+{delta:.2f}',11,color=color)
text(825,447,'ASR gain (percentage points); paired task-cluster 95% CI',10)
text(65,396,'C  Reliability grows more than coverage',15,bold=True)
rel=[[100*M[m]['all']['overall']['ASR'],100*M[m]['all']['overall']['FT_record'],100*R['reliability'][m]['all_three_success_fraction']] for m in MODELS]
bars(75,155,535,210,['Single-trial ASR','At least 1 success','All 3 successful'],rel)
text(75,116,'All-3 denominator: 797 records with three retained trials.',10)
text(75,100,'e4 -> ec0: ASR 69.34 -> 76.88; coverage 86.59 -> 89.22; all-3 49.06 -> 60.48.',9)
text(710,396,'D  Success at different action budgets',15,bold=True)
lp=LinePlot();lp.x=740;lp.y=155;lp.width=470;lp.height=210
lp.data=[[(0,0)]+[(b,100*M[m]['all']['overall']['success_by_budget'][str(b)]) for b in [100,200,300,400,600]] for m in MODELS]
lp.xValueAxis.valueMin=0;lp.xValueAxis.valueMax=600;lp.xValueAxis.valueStep=100
lp.yValueAxis.valueMin=0;lp.yValueAxis.valueMax=100;lp.yValueAxis.valueStep=20
lp.yValueAxis.visibleGrid=True;lp.yValueAxis.gridStrokeColor=GRID;lp.xValueAxis.strokeColor=GRID;lp.yValueAxis.strokeColor=GRID
for i,color in enumerate(COLORS):lp.lines[i].strokeColor=color;lp.lines[i].strokeWidth=2.2
d.add(lp);text(975,116,'Allowed environment action steps',10,anchor='middle')
text(740,100,'Both-success pairs (n=1,462): e4 158.70 steps -> ec0 147.11 steps.',10)
text(50,57,'Inference is shared within All. Development scores use a different protocol and task mix. Unseen means outside the current RL pool.',10)
text(50,40,'Confidence intervals describe task variation, not variation across independent training runs. Additional matched controls are still pending.',10)
pdf=P/'all_results.pdf';renderPDF.drawToFile(d,str(pdf))
doc=pymupdf.open(pdf);doc[0].get_pixmap(matrix=pymupdf.Matrix(1.4,1.4),alpha=False).save(P/'all_results.png')
print(P/'all_results.png')
