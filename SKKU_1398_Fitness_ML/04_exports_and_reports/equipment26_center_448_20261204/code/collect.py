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
 return replay,val,load
def augment(src,ref,k,rng):
 if k==0:return src,ref
 ht,wd=src.shape[:2]
 # Draw a perturbed viewing window in normalized coordinates, with letterbox-gray exterior.
 dx,dy=rng.uniform(-.055,.055,2);sc=rng.uniform(.865,1.135)
 x0,y0=(1-sc)*.5+dx,(1-sc)*.5+dy
 factor=620/max(ht,wd);w,h=round(wd*factor),round(ht*factor)
 b=np.clip((ref-np.array([x0,y0,x0,y0]))/sc,0,1)
 arr=Image.fromarray(src).transform((w,h),Image.Transform.AFFINE,(wd*sc/w,0,wd*x0,0,ht*sc/h,ht*y0),Image.Resampling.BILINEAR,fillcolor=(114,114,114))
 lookup=np.clip(np.arange(256)*rng.uniform(.78,1.20)+rng.uniform(-15,15),0,255).astype('u1')
 a=lookup[np.asarray(arr)]
 if k%2:
  a=a[:,::-1].copy();b[[0,2]]=1-b[[2,0]]
 if k%3==0:
  size=rng.uniform(.21,.34,2)
  pos=rng.uniform(0,1-size);low=b[:2]+pos*(b[2:]-b[:2])
  high=low+size*(b[2:]-b[:2])
  x1,y1=(low*[w,h]).astype(int);x2,y2=(high*[w,h]).astype(int)
  a[y1:y2,x1:x2]=114
 return a,b
def collect():
 tapped('work/feature.tflite')
 r=Runner('work/feature.tflite')
 rng=np.random.default_rng(SEED)
 records=[]
 for i in rep:
  raw=load_img(f'photos/{i:02}.jpg')
  for k in range(20):
   a,box=augment(raw,np.array(lab[i][1:]),k,rng)
   xs,ps,bs,_=feat(r,a)
   records.append((xs[-1],ps[-196:],ious(bs[-196:],box),i,k))
 print('center',len(records),flush=True)
 np.savez('work/ctr.npz',**dict(zip(['X','P','I','id','variant'],(np.stack(v)for v in zip(*records)))))
 replay,val,load=sources()
 print('training replay',len(replay),'validation',len(val),flush=True)
 fields=['image_filename','split','duplicate_group']
 Path('out/archive_splits.json').write_text(json.dumps([{k:row[k] for k in fields} for row in replay+val]))
 records=[]
 for j,row in enumerate(replay):
  a=load(row)
  xs,ps,_,_=feat(r,a)
  records.append((xs[-1],ps[-196:]))
  if j%100==0:print('replay',j,flush=True)
 np.savez('work/replay.npz',X=np.stack([v[0] for v in records]),P=np.stack([v[1] for v in records]))
if __name__=='__main__':collect()
