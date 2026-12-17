"""Proof PDFs arrange full, unaltered JPEGs. Preview PNGs are page renders."""
from inventory import *
from reportlab.pdfgen.canvas import Canvas
import pypdfium2 as pdf
def render(infile,page,out,scale=1):
    doc=pdf.PdfDocument(str(infile))
    img=doc[page].render(scale=scale).to_pil()
    img.save(str(out))
    doc.close()
def sheet(keys,out,cols=8):
    ps=getpairs()
    w,h=(222,125)
    W,H=cols*w,len(keys)*2*(h+18)
    dest=D/'work'/f'{out}.pdf'
    c=Canvas(str(dest),pagesize=(W,H))
    for row,k in enumerate(keys):
        frames=None
        if '=' in k:k,frames=k.split('=');frames=[int(t) for t in frames.split(',')]
        if '_' in k:
            dirs=[D/'work'/'replay'/k/arm for arm in (['e4b','ec1'] if k=='0223_r1' else ['e4','ec0'])]
        else:dirs=[src(ps[k],arm) for arm in ['rl','ec']]
        for j,d in enumerate(dirs):
            n=len(list(d.glob('t???.jpg')))-1
            if n<1:continue
            label=d.name.split('_r0')[0].split('__')[-1] if '_' not in k else d.name
            y=H-(2*row+j+1)*(h+18)
            idx=frames or list(dict.fromkeys([0,round(n*.12),round(n*.25),round(n*.42),round(n*.58),round(n*.78),n-2,n]))
            for i,t in enumerate(idx):
                if t<0:t=n+t+1
                if t>n:continue
                x=i*w
                c.drawImage(str(d/f't{t:03d}.jpg'),x,y,w-1,(w-1)*9/16)
                c.setFont('Helvetica-Bold',10)
                c.setFillColor('#11604f' if j else '#80341e')
                c.drawString(x+2,y+h+4,f"{k} {'EC' if j else 'RL'}  {label[:17]}   {t}/{n}")
    c.showPage();c.save();render(dest,0,dest.with_suffix('.png'))
if __name__=='__main__':
    sheet(sys.argv[2:],sys.argv[1])
