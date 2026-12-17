import csv,hashlib,json,zipfile,re,collections
from html.parser import HTMLParser
from pathlib import Path
from io import BytesIO
from inventory import D,R,read
import pypdfium2 as pdf
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from PIL import Image
B=D/'MC_frames'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=json.load(open(B/'catalog.json'))
def require(p):
    assert p.exists() and p.stat().st_size>0,p
class H(HTMLParser):
    def handle_starttag(self,tag,attrs):
        links=[v for k,v in attrs if k in ('href','src')]
        for u in links:require(B/u)
html=(B/'index.html').read_text()
H().feed(html)
assert json.loads(html.split('application/json">',1)[1].split('</script>',1)[0])==c
assert len(c)==27 and len(set(k['id'] for k in c))==27
for u in re.findall(r'\]\(([^)]+)\)',(B/'README.md').read_text()):
    if not u.startswith('https://'):require(B/u)
files=read('MC_frames/frames.csv')+read('MC_frames/G01_salmon.csv')
assert len(files)==467 and len({r['sha256'] for r in files})==463
assert len(list((B/'frames').glob('*/*.jpg')))==467
for r in files:
    assert sha(B/r['file'])==r['sha256']==sha(R/r['origin'])
    with Image.open(B/r['file']) as im:assert im.size==(640,360);im.verify()
for r in c:
    for a in r['arms']:
        assert [f['step'] for f in a['frames'] if f['panel']>0]==r['aligned_steps']+[a['steps']]
        assert all((B/f['file']).is_file() for f in a['frames'])
    if r['source']=='replay':
        for a in r['arms']:
            check=json.load(open(B/'checks'/f"{r['key']}_{a['model']}.json"))
            assert all(check['check'].values())
assert len(read('MC_frames/replay_checks.csv'))==22 and all(q['matches']!='' for q in read('MC_frames/replay_checks.csv'))
assert len(read('MC_frames/MCU_all_repeats.csv'))==48
assert len(read('MC_frames/dev_potato.csv'))==32
print('Provenance OK')
p=pdf.PdfDocument(str(B/'MC_comparisons.pdf'))
assert len(p)==31
keys=['Overview']
for q in c:
    keys.append(q['id'])
    if q['id']=='R04':keys.extend(['E01','E02'])
    if q['id']=='S04':keys.append('G01')
for i,k in enumerate(keys+['Paper']):
    doc=pdf.PdfDocument(str(B/'pdf'/f'{k}.pdf'))
    assert len(doc)==1
    with Image.open(B/'preview'/f'{k}.png') as img:assert img.width>=1900 and img.height>=970;img.verify()
    if k!='Paper':
        assert p[i].get_size()==doc[0].get_size()
        assert p[i].render(scale=.65).to_pil().tobytes()==doc[0].render(scale=.65).to_pil().tobytes(),k
    doc.close()
p.close()
for fn,n in [('MC_comparisons',31),('Paper',1)]:
    pres=Presentation(str(B/(fn+'.pptx')))
    assert len(pres.slides)==n
    for i,s in enumerate(pres.slides):
        pics=[sh for sh in s.shapes if sh.shape_type==MSO_SHAPE_TYPE.PICTURE]
        name=keys[i] if n==31 else 'Paper'
        assert len(pics)=={'E01':0,'E02':0,'G01':16,'Overview':12}.get(name,8),name
        for sh in s.shapes:
            assert sh.left>=-5 and sh.top>=-5 and sh.left+sh.width<=pres.slide_width+5 and sh.top+sh.height<=pres.slide_height+5,(name,sh.name)
        for sh in pics:
            assert sh.image.blob==(B/sh.name).read_bytes(),(name,sh.name)
            assert .001<1-sh.crop_left-sh.crop_right<=1.00001
print('31-page PDF, per-page previews, two editable decks and original picture data OK')
with zipfile.ZipFile(D/'MC_sequences.zip') as z:
    rows=list(csv.DictReader(z.read('sequence_index.csv').decode('utf-8-sig').splitlines()))
    assert len(rows)==6711
    mapping={r['origin']:r['sha256'] for r in rows}
    assert all(mapping[r['origin']]==r['sha256'] for r in files)
    for r in rows:assert hashlib.sha256(z.read(r['file'])).hexdigest()==r['sha256']
print('Sequences OK')
allfiles=sorted(f for f in B.rglob('*') if f.is_file() and f.name!='SHA256SUMS')
(B/'SHA256SUMS').write_text(''.join(sha(f)+'  '+str(f.relative_to(B))+'\n' for f in allfiles))
out=D/'MC_frames.zip'
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for f in allfiles+[B/'SHA256SUMS']:z.write(f,str(f.relative_to(D)))
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(allfiles)+1
print('Delivery',len(allfiles)+1,'files',out.stat().st_size,'bytes')

