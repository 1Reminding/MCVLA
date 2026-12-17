"""Place original JPEGs in PDF and editable PowerPoint layouts. GUI viewports are non-destructive."""
from inventory import *
from proof import render
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR,PP_ALIGN,MSO_AUTO_SIZE
from pptx.dml.color import RGBColor
from io import BytesIO
B=D/'MC_frames'
for d in ['pdf','preview']:(B/d).mkdir(exist_ok=True)
C=json.load(open(B/'catalog.json'))
by={c['id']:c for c in C}
group=read('MC_frames/G01_salmon.csv')
blue='#2D5380'
teal='#067463'
rust='#AA472A'
dark='#152C39'
gray='#495F6B'
line='#CDD9DA'
paper='#FFFFFF'
pale='#F0F5F4'
ochre='#966322'
for fam,suf in [('Regular','Sans'),('Bold','Sans-Bold'),('Mono','SansMono')]:
    pdfmetrics.registerFont(TTFont(fam,'/usr/share/fonts/truetype/dejavu/DejaVu'+suf+'.ttf'))
W,H=1080,607.5
deck=Presentation()
deck.slide_width=Pt(W)
deck.slide_height=Pt(H)
deck.core_properties.author='MCVLA'
deck.core_properties.title='Minecraft | Matched trajectories'
book=canvas.Canvas(str(B/'MC_comparisons.pdf'),pagesize=(W,H))
book.setTitle('Minecraft | Matched trajectories')
book.setAuthor('MCVLA')
labels={'smelt':'Smelting','craft':'Crafting','mine':'Collection','kill':'Combat'}
def rgb(c):return RGBColor.from_string(c[1:])
def start(name,title):
    global pdfs,card,slide,key
    key=name
    card=canvas.Canvas(str(B/'pdf'/f'{name}.pdf'),pagesize=(W,H))
    card.setTitle(title)
    card.setAuthor('MCVLA')
    pdfs=[book,card]
    book.bookmarkPage(name)
    book.addOutlineEntry(name+'   '+title,name)
    slide=deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb=rgb(paper)
def finish():
    for pdf in pdfs:pdf.showPage()
    card.save()
    render(B/'pdf'/f'{key}.pdf',0,B/'preview'/f'{key}.png',1.8 if key=='Overview' else 2)
def rect(x,y,w,h,color):
    for pdf in pdfs:
        pdf.setFillColor(HexColor(color));pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
    sh=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
    sh.fill.solid();sh.fill.fore_color.rgb=rgb(color);sh.line.fill.background()
    sh.shadow.inherit=False
def text(x,y,t,size=12,style='Regular',color=dark,width=0,align='left'):
    if not width:width=W-x-21
    orig=size
    while pdfmetrics.stringWidth(t,style,size)>width-1:size-=.25
    assert size>=7.8,(key,t,size)
    for pdf in pdfs:
        pdf.setFillColor(HexColor(color));pdf.setFont(style,size)
        yy=H-y-size*.82
        if align=='left':pdf.drawString(x,yy,t)
        if align=='right':pdf.drawRightString(x+width,yy,t)
        if align=='center':pdf.drawCentredString(x+width/2,yy,t)
    sh=slide.shapes.add_textbox(Pt(x),Pt(y-size*.10),Pt(width),Pt(size*1.37))
    tf=sh.text_frame
    tf.word_wrap=False;tf.auto_size=MSO_AUTO_SIZE.NONE
    tf.margin_bottom=tf.margin_left=tf.margin_right=tf.margin_top=Pt(0);tf.vertical_anchor=MSO_ANCHOR.TOP
    p=tf.paragraphs[0];p.alignment={'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT,'center':PP_ALIGN.CENTER}[align]
    p.space_before=p.space_after=Pt(0)
    r=p.add_run();r.text=t;r.font.size=Pt(size*.96)
    r.font.name='Consolas' if style=='Mono' else 'Arial';r.font.bold=(style=='Bold');r.font.color.rgb=rgb(color)
def pic(f,x,y,w,h,view=1):
    # Clip through the slide and PDF viewing rectangle only. Pictures keep original pixels.
    sw=max(w*view,h*640/360);sh=sw*360/640
    xx=x-(sw-w)/2;yy=y-(sh-h)/2
    for pdf in pdfs:
        pdf.saveState();p=pdf.beginPath();p.rect(x,H-y-h,w,h);pdf.clipPath(p,stroke=0)
        pdf.drawImage(str(B/f),xx,H-yy-sh,sw,sh);pdf.restoreState()
    s=slide.shapes.add_picture(str(B/f),Pt(x),Pt(y),Pt(w),Pt(h))
    s.crop_left=s.crop_right=(1-w/sw)/2
    s.crop_top=s.crop_bottom=(1-h/sh)/2
    s.name=str(f)
def frame(c,a,k):return next(f for f in c['arms'][a]['frames'] if f['panel']==k)
def view(c):
    if c['id']=='R02':return 1.95
    if c['id'] in ('R01','R04','C03','C05','C02','C01'):return 1.34
    if c['family'] in ('smelt','craft'):return 1.54
    return 1
def top(left,right):
    rect(28,24,10,10,teal);rect(40,24,10,10,blue)
    text(61,23,left,11,'Bold',gray,730)
    text(785,23,right,11,'Mono',gray,267,'right')
def footer(left,right=''):
    rect(28,559,1024,1,line)
    text(28,574,left,11,'Regular',gray,760 if right else 1024)
    if right:text(788,574,right,10,'Mono',gray,264,'right')
def cardpage(c):
    tag=c['id'];rep=c['source']=='replay'
    start(tag,c['en'])
    area='MCU ALL  /  ZERO  /  ACTION REPLAY' if rep else 'TRAINING  /  ORIGINAL OBSERVATIONS'
    top('MCVLA     /     '+area,tag+'    /    '+labels[c['family']].upper())
    text(28,50,c['en'],29,'Bold',dark,620)
    stamp='Update 150    /    '+('outside' if not c.get('pool') else 'inside')+' the RL task pool' if rep else f"Round {c['round']}   /   env {c['env']}   /   {c['n_prior']} prior consolidations"
    text(644,64,stamp,12,'Regular',gray,408,'right')
    rect(28,95,1024,1.2,line)
    X=[110,345,580,826]
    w=226;h=w*9/16
    for j,x in enumerate(X):
        t=('STEP   '+str(c['aligned_steps'][j])) if j<3 else 'EACH ROLLOUT AT END'
        text(x,111,t,12,'Bold',gray,w,'center')
    rect(814,109,1,333,line)
    for a,(y,arm) in enumerate(zip([135,310],c['arms'])):
        co=(blue,teal)[a]
        rect(28,y+3,4,44,co)
        text(40,y+4,arm['side'],21,'Bold',co,64)
        text(40,y+32,arm['model'],12,'Mono',gray,64)
        text(28,y+85,'SUCCESS' if arm['won'] else 'TIMEOUT',10,'Bold',teal if arm['won'] else rust,78)
        text(28,y+104,str(arm['steps'])+' steps',11,'Regular',dark,78)
        for j,x in enumerate(X):pic(frame(c,a,j+1)['file'],x,y,w,h,view(c))
        rect(X[3],y+h,w,3,teal if arm['won'] else rust)
        text(X[3],y+h+8,'STEP  '+str(arm['steps'])+'    /    '+('SUCCESS' if arm['won'] else 'TIMEOUT'),10.7,'Bold',teal if arm['won'] else rust,w,'center')
    text(28,474,c['title'],19,'Bold',dark,1024)
    text(28,509,c['desc'],14,'Regular',dark,1024)
    caption=('Logged actions re-rendered in MineStudio. ' if rep else 'Paired training observations from sequence 1. ')+('GUI enlarged. ' if view(c)>1 else '')+'Outcomes follow the task verifier.'
    footer(caption,('Trial '+c['key']+'   /   ' if rep else '')+'Seed '+str(c['seed']))
    finish()
def overview():
    start('Overview','Selected comparisons')
    top('MCVLA     /     MINECRAFT     /     SELECTED COMPARISONS','RL    /    EC')
    text(28,48,'Where the two rollouts diverge',27,'Bold')
    text(28,87,'Each pair shows the same environment step. The top row uses MCU All action replays. The bottom row uses training observations.',12,'Regular',gray)
    for i,(k,col) in enumerate([('R02',3),('R01',3),('R03',3),('S01',2),('B01',2),('M02',3)]):
        c=by[k];x=28+(i%3)*346;y=126+(i//3)*211
        text(x,y,k+'   '+c['en'],13,'Bold',dark,252)
        step=c['aligned_steps'][col-1]
        text(x+253,y+1,'Step '+str(step),10.6,'Mono',gray,79,'right')
        for a in [0,1]:
            arm=c['arms'][a];xx=x+a*168
            pic(frame(c,a,col)['file'],xx,y+25,164,104,view(c))
            co=[blue,teal][a]
            rect(xx,y+129,164,3,co)
            text(xx,y+143,arm['side'],12,'Bold',co,31)
            text(xx+27,y+143,('Success' if arm['won'] else 'Timeout')+'   /   '+str(arm['steps']),10.6,'Regular',dark,137,'right')
    footer('Numbers below each view give the final outcome and total steps. Examples were selected for visual contrast.','MCVLA   /   FIELD GUIDE')
    finish()
def group_page():
    start('G01','Cooked salmon, all eight samples')
    top('MCVLA     /     TRAINING     /     ORIGINAL OBSERVATIONS','G01    /    SMELTING')
    text(28,52,'Cooked salmon across eight attempts',26,'Bold')
    text(28,90,'One reset seed, eight paired training samples. Every column shows the last observation of each rollout.',13,'Regular',gray)
    rect(28,119,1024,1,line)
    for i in range(8):
        x=108+i*119
        text(x,136,'ENV  '+str(48+i),11,'Bold',gray,111,'center')
    for a,(y,side,n,col) in enumerate([(162,'RL',5,blue),(315,'EC',8,teal)]):
        text(28,y+22,side,20,'Bold',col,70)
        text(28,y+51,str(n)+' / 8',16,'Bold',dark,70)
        for i,g in enumerate(q for q in group if q['side']==side):
            x=108+i*119
            pic(g['file'],x,y,111,96,2.2)
            co=teal if int(g['won']) else rust
            rect(x,y+96,111,3,co)
            text(x,y+107,('Pass' if int(g['won']) else 'Timeout')+'  '+g['steps'],10,'Bold',co,111,'center')
    text(28,479,'Same setup, different outcomes',18,'Bold')
    text(28,511,'The RL run times out in environments 49, 50 and 53. The EC run finishes all eight. S03 and S04 show two of these pairs.',13,'Regular',dark)
    footer('One training group sampled under one seed. Terminal views are enlarged. Steps come from logs.','Round 110   /   Seed 12000339')
    finish()

def auditpage():
    start('E01','All repeats for the four replayed tasks')
    top('MCVLA     /     MCU ALL     /     ORIGINAL EVALUATION LOGS','E01    /    REPEATED TRIALS')
    text(28,49,'All three trials for each replayed task',26,'Bold')
    text(28,90,'Cells give environment steps to success or timeout. The underlined trial in each row pair is the one shown in the replay.',13,'Regular',gray)
    recs={}
    focus=[c for c in C if c['source']=='replay']
    assert len(focus)==4
    needed={c['trial'].rsplit('_',1)[0] for c in focus}
    sub=[]
    for model in ['e4','ec0','e4b','ec1']:
        for f in sorted((R/'outputs/eval/ec_phase2_all'/model).glob('worker*/results.jsonl')):
            for row in map(json.loads,open(f)):
                if row['record_id'] in needed:
                    assert row['status']=='complete'
                    recs[(row['trial_id'],model)]=row
                    sub.append({k:row[k] for k in 'trial_id task model_id repeat_index reset_seed inference_seed success environment_action_steps seen_in_current_rl_pool'.split()})
    assert len(recs)==48
    write('MC_frames/MCU_all_repeats.csv',sub)
    for j,t in enumerate(['Task','Run','Trial 1','Trial 2','Trial 3','Passes']):
        text([28,307,426,575,724,904][j],130,t,12,'Bold',gray,[275,100,145,145,145,140][j],'left' if j<2 else 'center')
    for i,c in enumerate(focus):
        y=153+83*i;rect(28,y,1024,1,line)
        text(28,y+17,c['id']+'   '+c['en'],14,'Bold',dark,269)
        text(28,y+42,('In' if c['pool'] else 'Outside')+' the RL task pool',11,'Regular',gray,269)
        for a,u in enumerate(c['arms']):
            v=y+9+32*a
            text(307,v+5,u['side']+'   '+u['model'],13,'Bold',[blue,teal][a],108)
            score=0
            for t in range(3):
                tid=c['trial'][:-1]+str(t);r=recs[(tid,u['model'])]
                assert r['task']==c['task']
                ok=r['success'];score+=int(ok)
                x=426+149*t
                rect(x,v,145,27,'#E5F4EE' if ok else '#F9EEE9')
                text(x,v+7,('Pass' if ok else 'Timeout')+'  '+str(r['environment_action_steps']),12,'Bold',teal if ok else rust,145,'center')
                if tid==c['trial']:
                    assert r['environment_action_steps']==u['steps'] and r['success']==u['won']
                    rect(x,v+25,145,2,dark)
            text(904,v+5,f'{score} / 3',14,'Bold',dark,140,'center')
    text(28,503,'These four cases were chosen after inspecting outcomes. They illustrate behavior and cannot estimate the average gain.',13,'Regular',dark)
    text(28,529,'The companion CSV includes both training sequences for all four configurations, including runs absent from the replay pages.',12,'Regular',gray)
    footer('MCU All zero. Each pair above uses a fixed training sequence and the same three trial seeds.','4 tasks   /   24 shown trials')
    finish()
def evidence():
    start('E02','Stability in evaluation logs')
    top('MCVLA     /     EVALUATION LOGS     /     BOTH TRAINING SEQUENCES','E02    /    REPEATABILITY')
    text(28,49,'How often does a policy finish?',26,'Bold')
    text(28,88,'Baked potato in the development set. Each cell shows the number of environment steps in one attempt.',13,'Regular',gray)
    rows=read('../ec_transfer_audit_20261215/first_eligible_heldout.csv')
    assert len(rows)==32 and all(q['task']=='craft_item:baked_potato' for q in rows)
    write('MC_frames/dev_potato.csv',[{k:r[k] for k in ['task','seed','model','steps','won']} for r in rows])
    for j in range(8):
        text(193+j*97,126,'Trial '+str(j+1),11.5,'Bold',gray,91,'center')
    text(965,126,'Passes',11.5,'Bold',gray,86,'center')
    for i,model in enumerate(['e4','ec0','e4b','ec1']):
        y=148+38*i+9*(i//2)
        text(28,y+10,'Run '+str(i//2),12,'Regular',gray,74)
        text(93,y+10,['RL','EC'][i%2]+'   '+model,12,'Bold',[blue,teal][i%2],99)
        s=0
        for j,r in enumerate(sorted((r for r in rows if r['model']==model),key=lambda x:x['seed'])):
            assert int(r['seed'])==40000003+j
            ok=int(r['won']);s+=ok
            x=193+j*97
            rect(x,y,91,32,'#E5F4EE' if ok else '#F9EEE9')
            text(x,y+9,r['steps'] if ok else 'Timeout',12,'Bold',teal if ok else rust,91,'center')
        text(965,y+9,str(s)+' / 8',13,'Bold',dark,86,'center')
    text(28,320,'The development trials use different seeds from the MCU All replay in R02. These 32 outcomes come entirely from logs.',12,'Regular',gray)
    rect(28,350,1024,1,line)
    text(28,372,'MCU All zero across 797 configurations with three valid trials',17,'Bold')
    a=read('../ec_transfer_audit_20261215/all_repeat.csv')
    d=[next(r for r in a if r['model']==m and r['suite']=='zero' and r['weighting']=='macro') for m in ('RL150','EC150')]
    for x,key,heading in [(28,'any','At least one success'),(555,'all_three','Three successes')]:
        text(x,413,heading,14,'Bold',gray,360)
        delta=float(d[1][key])-float(d[0][key])
        text(x+360,413,f'+{delta:.2f} pp',14,'Bold',teal,120,'right')
        for i,a in enumerate(d):
            val=float(a[key]);y=449+37*i
            text(x,y,['RL','EC'][i],13,'Bold',[blue,teal][i],36)
            rect(x+44,y+2,347,10,pale);rect(x+44,y+2,347*val/100,10,[blue,teal][i])
            text(x+394,y-1,f'{val:.2f}%',14,'Bold',dark,86,'right')
    footer('Three task categories weighted equally. Rates are averaged across the two runs of each method.','pp = percentage points')
    finish()
def main():
    overview()
    for c in C:
        cardpage(c)
        if c['id']=='R04':auditpage();evidence()
        if c['id']=='S04':group_page()
    book.save();deck.save(B/'MC_comparisons.pptx')
    print(len(deck.slides),'pages built')
if __name__=='__main__':main()
