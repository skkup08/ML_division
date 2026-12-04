from tap import *
from pathlib import Path
import zipfile,json,io,hashlib
SEED=1398
def sources():
 zs=[zipfile.ZipFile(f'{i}.zip')for i in range(3)]
 manifest=json.loads(zs[0].read('equipment26_min100_v2/manifest.json'))
 paths={f.partition('/')[2]:(z,f) for z in zs[::-1]for f in z.namelist() if '/images/' in f}
 skip={r['duplicate_group']for r in manifest if r['split']!='train'}
 local={hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('photos').glob('*.jpg')}
 rng=np.random.default_rng(SEED)
 replay=[]
 for cid in range(26):
  choices=[r for r in manifest if r['split']=='train' and cid in {q['class_id']for q in r['boxes']}]
  rng.shuffle(choices);ct=0
  for r in choices:
   if r['duplicate_group'] in skip:continue
   skip.add(r['duplicate_group']);replay.append(r);ct+=1
   if ct>=20:break
 val=[r for r in manifest if r['split']=='val']
 def load(r):
  z,f=paths['images/'+r['split']+'/'+r['image_filename']]
  a=z.read(f);h=hashlib.sha256(a).hexdigest()
  assert h==r.get('output_sha256',r['source']['sha256']) and h not in local
  return load_img(io.BytesIO(a))
 return replay,val,[r for r in manifest if r['split']=='test'],load
