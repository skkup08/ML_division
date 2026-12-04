"""Train the two 1x1 classification layers of the stride-32 branch.
The other two scales and box branch are frozen. Only original training split items
are replayed (soft probability targets from the unmodified 448 model)."""
import json,sys,numpy as np,hashlib
from graph import *
from ref import lab,rep
SEED=1398
FOLDS=[list(map(int,x)) for x in np.array_split(np.random.default_rng(SEED+1).permutation(rep),4)]
BASE=read_weights()
def local_features(D,allowed):
 rows=[]
 for x,ps,ov,id,k in zip(*(D[t]for t in ['X','P','I','id','variant'])):
  if id not in allowed:continue
  cid=lab[id][0];obj=ps.max(-1)
  # Match high-overlap candidates with some preference for trained foreground sites.
  quality=ov+.029*np.log(obj+1e-5)
  idx=np.argsort(-quality)[:5]
  other=np.setdiff1d(np.arange(196),idx)
  hard=other[np.argsort(-obj[other])[:13]]
  rand=np.random.default_rng(id*500+k).choice(np.setdiff1d(other,hard),10,replace=False)
  sel=np.r_[idx,hard,rand]
  y=np.zeros((len(sel),26),dtype='f4')
  y[:5,cid]=np.array([.90,.79,.65,.52,.40])*np.clip(ov[idx]/.65,.4,1)
  # Do not pull down overlapping alternative correct anchors as aggressively.
  y[5:,cid]=ps[sel[5:],cid]*(ov[sel[5:]]>=.50)
  rows.append((x[sel],y))
 return np.concatenate([x for x,y in rows]),np.concatenate([y for x,y in rows])
def replay_features(D):
 R=np.random.default_rng(SEED)
 X=[];Y=[]
 for x,ps in zip(D['X'],D['P']):
  top=np.argsort(-ps.max(-1))
  sel=np.r_[top[:12],R.choice(top[12:],12,replace=False)]
  X.append(x[sel]);Y.append(ps[sel])
 return np.concatenate(X),np.concatenate(Y)
def learn(tag,DC,DR):
 held=[] if tag=='center' else FOLDS[int(tag[-1])]
 use=sorted(set(rep)-set(held))
 assert set(use).isdisjoint(held) and set(use) <= set(rep)
 X,Y=local_features(DC,use)
 A,B=DR
 w=[v.copy()for v in BASE[2]];mom=[np.zeros_like(v) for v in w];vel=[np.zeros_like(v) for v in w]
 rng=np.random.default_rng(SEED)
 epochs=50;t=0;history=[]
 for epoch in range(epochs):
  lr=.0011*(.1+.9*.5*(1+np.cos(np.pi*epoch/epochs)))
  batch=rng.permutation(len(X))
  for st in range(0,len(X),384):
   t+=1
   sel=batch[st:st+384];rr=rng.integers(len(A),size=len(sel))
   x=np.concatenate((X[sel],A[rr]));y=np.concatenate((Y[sel],B[rr]))
   L,H,D=net(x,w,True)
   err=(expit(L)-y)/len(sel)
   err[len(sel):]*=2.5
   dz=err@w[2].T*D
   grad=[x.T@dz,dz.sum(0),H.T@err,err.sum(0)]
   for j,(par,g,m,v) in enumerate(zip(w,grad,mom,vel)):
    g+=.0008*(par-BASE[2][j])
    m*=.90;m+=.10*g
    v*=.999;v+=.001*np.square(g)
    par-=lr*(.6 if j<2 else 1)*(m/(1-.90**t))/(np.sqrt(v/(1-.999**t))+1e-7)
  if epoch in [0,9,19,29,39,49]:
   L=net(X,w)
   loss=float(np.mean((np.logaddexp(0,L)-Y*L).sum(-1)))
   acc=float(np.mean(L[::28].argmax(-1)==Y[::28].argmax(-1)))
   history.append(dict(epoch=epoch+1,train_site_BCE=loss,matched_site_top1=acc))
 weights=[*BASE[:2],w]
 file=Path('out/equipment26_center_448.tflite' if tag=='center' else 'work/'+tag+'.tflite')
 export(file,weights)
 np.savez('work/'+tag+'.npz',*w)
 rec=dict(model_file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),train=use,heldout=held,n_replay=len(A)//24,steps=t,parameter_count=sum(p.size for p in w),history=history)
 print(tag,len(use),history[0],history[-1],flush=True)
 return rec
if __name__=='__main__':
 DC=dict(np.load('work/ctr.npz'));DR=replay_features(dict(np.load('work/replay.npz')))
 records={tag:learn(tag,DC,DR) for tag in ['center','fold0','fold1','fold2','fold3']}
 Path('out/training.json').write_text(json.dumps(records,indent=2))
