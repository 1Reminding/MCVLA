"""Compact two-column manuscript figure with three replayed MCU cases."""
import figures as f
from figures import rect,pic,frame,text,blue,teal,dark,gray,rust,line,by,B,D,Pt
from reportlab.pdfgen.canvas import Canvas
from pathlib import Path
f.W=820
f.H=364
f.deck.slide_width=Pt(f.W);f.deck.slide_height=Pt(f.H)
f.book=Canvas(str(D/'work/plate-proof.pdf'),pagesize=(f.W,f.H))
f.start('Paper','Furnace and recipe comparisons')
X=[57,243,438,633]
w=179
for i,(x,wd,t) in enumerate([(57,365,'Baked potato'),(438,179,'White glazed terracotta'),(633,179,'Enchanting table')]):
    text(x,10,t,14,'Bold',dark,wd,'center')
    rect(x,31,wd,1.05,gray)
for x,t in zip(X,['Step 280','Final observation','Step 392','Step 152']):
    text(x,38,t,11.6,'Bold',gray,w,'center')
for x in [429,624]:rect(x,37,1,279,line)
for i,y in enumerate([58,193]):
    rect(6,y+30,3,39,[blue,teal][i])
    text(13,y+41,['RL','EC'][i],16,'Bold',[blue,teal][i],40)
    for j,(tag,pnl,z,labels) in enumerate([
        ('R02',3,1.95,['Fuel only','Baked potato ready']),
        ('R02',4,1.95,['In output slot at 600','In hotbar at 286']),
        ('R03',3,1.52,['Fuel slot empty','White tile ready']),
        ('R01',3,1.34,['Chestplate preview','Enchanting table ready'])]):
        pic(frame(by[tag],i,pnl)['file'],X[j],y,w,w*9/16,z)
        text(X[j],y+107,labels[i],12,'Bold' if j==1 else 'Regular',([rust,teal][i] if j==1 else dark),w,'center')
rect(6,325,806,.85,line)
text(7,336,'MCU All  /  Logged actions replayed in MineStudio. Each vertical pair shares a trial. The final views use separate end steps.',10.8,'Regular',gray,805)
f.finish();f.book.save();f.deck.save(B/'Paper.pptx')
f.render(B/'pdf/Paper.pdf',0,B/'preview/Paper.png',2.75)
f.render(B/'pdf/Paper.pdf',0,D/'work/Paper.png',1.26)

