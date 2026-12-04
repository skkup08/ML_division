"""Private input contract: one foreground box per labeled station image."""
import csv,sys
from collect import *

rows=list(csv.DictReader(open('labels.csv',encoding='utf-8-sig')))
active=[q for q in rows if q['pool'] in ('core','trial_only')]
core=[q for q in active if q['pool']=='core']
field=[q for q in core if any(q['fold'+str(i)]=='eval' for i in (1,2,3))]
assert (len(rows),len(active),len(core),len(field))==(63,57,44,20)
assert len(set(q['sha256']for q in rows))==len(rows)
for q in rows:
 assert hashlib.sha256(Path('photos',q['photo_id']+'.jpg').read_bytes()).hexdigest()==q['sha256']
def label(q):
 c=int(q['yolo_id'] if q['pool']=='core' else q['candidate_yolo_id'])
 b=np.array([float(q[f])for f in ('x_min','y_min','x_max','y_max')])
 assert 0<=c<26 and (b>=0).all() and (b<=1).all() and (b[2:]>b[:2]).all()
 return [(c,b)]
def gold(q):
 return [(b['class_id'],np.array([x-w/2,y-h/2,x+w/2,y+h/2])) for b in q['boxes'] for x,y,w,h in [b['xywh']]]
def variant(src,box,j,seed):
 if j==0:return src,box.copy()
 rng=np.random.default_rng(seed)
 h,w=src.shape[:2];dx,dy=rng.uniform(-.04,.04,2);scale=rng.uniform(.90,1.12)
 u,v=(1-scale)*.5+dx,(1-scale)*.5+dy
 b=np.clip((box-[u,v,u,v])/scale,0,1)
 nw,nh=round(w*640/max(w,h)),round(h*640/max(w,h))
 im=Image.fromarray(src).transform((nw,nh),Image.Transform.AFFINE,(w*scale/nw,0,u*w,0,h*scale/nh,v*h),Image.Resampling.BILINEAR,fillcolor=(114,114,114))
 a=np.clip(np.asarray(im).astype('f4')*rng.uniform(.84,1.16)+rng.uniform(-8,8),0,255).astype('u1')
 if j%2:
  a=a[:,::-1].copy();b[[0,2]]=1-b[[2,0]]
 if j%5==4:
  side=np.sqrt(rng.uniform(.05,.10));low=b[:2]+rng.uniform(0,1,2)*(1-side)*(b[2:]-b[:2])
  x,y=(low*[nw,nh]).astype(int);xx,yy=((low+side*(b[2:]-b[:2]))*[nw,nh]).astype(int)
  a[y:yy,x:xx]=114
 return a,b
def sites(xs,ps,bs,gt,public=False):
 x,p,z=xs[-1],ps[-196:],bs[-196:]
 # Use only foreground matches for private photos. No background negatives.
 ov=np.stack([ious(z,b)for _,b in gt],axis=1)
 best=ov.max(1)
 pick=np.argsort(-(best+.027*np.log(1e-5+p.max(1))))[:5]
 y=np.zeros((5,26),dtype='f4')
 c=np.array([k for k,_ in gt])[ov[pick].argmax(1)]
 y[np.arange(5),c]=np.array([.90,.80,.66,.53,.40])*np.clip(best[pick]/.65,0,1)
 soft=p[pick]
 strength=np.where(best[pick]>=.30,.35 if public else .96,0.)[:,None]
 target=(strength*y+(1-strength)*soft).astype('f4')
 if public:
  other=np.setdiff1d(np.arange(196),pick)
  more=other[np.argsort(-p[other].max(1))[:5]]
  return x[np.r_[pick,more]], np.concatenate([target,p[more]])
 return x[pick],target
def cache(mode):
 r=Runner('work/tap.tflite')
 if mode=='center':
  pairs=[]
  for i,q in enumerate(active):
   a=load_img('photos/'+q['photo_id']+'.jpg');(c,box),=label(q)
   for j in range(10):
    v,b=variant(a,box,j,1398+i*100+j);xs,p,z,_=feat(r,v)
    pairs.append(sites(xs,p,z,[(c,b)]))
  X,Y=map(np.array,zip(*pairs))
  np.savez('work/center.npz',X=X.reshape(-1,10,5,80),Y=Y.reshape(-1,10,5,26))
  return
 replay,val,test,load=sources()
 assert (len(replay),len(val),len(test))==(520,204,205)
 assert not {q['duplicate_group'] for q in replay} & {q['duplicate_group'] for q in val+test}
 if mode=='public':
  pairs=[]
  for q in replay:
   xs,p,z,_=feat(r,load(q));pairs.append(sites(xs,p,z,gold(q),True))
  X,Y=map(np.array,zip(*pairs));np.savez('work/public.npz',X=X,Y=Y)
  return
 assert mode in ('field','val')
 ds=field if mode=='field' else val
 entries=[]
 for q in ds:
  a=load_img('photos/'+q['photo_id']+'.jpg')if mode=='field' else load(q)
  xs,p,z,raw=feat(r,a)
  fixed=p[:-196].argmax(0)
  entries.append((xs[-1],z[-196:],p[fixed,np.arange(26)],z[fixed],raw['scores'],raw['boxes']))
 np.savez('work/'+mode+'.npz',**{k:np.array(v,dtype='f4')for k,v in zip(['X','Z','fixed','boxes','base','basebox'],zip(*entries))})
if __name__=='__main__':
 cache(sys.argv[1])
