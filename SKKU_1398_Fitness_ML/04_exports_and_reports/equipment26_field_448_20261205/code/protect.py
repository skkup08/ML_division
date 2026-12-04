"""Development experiment after CV. Rehearse augmented training images and
penalize logit changes on that same train split. Tune only on public val."""
from learn import *
def guard(m):
 return (m['joint']>=186 and m['wrong_shown']<=15, m['joint'],-m['wrong_shown'],m['top3'])
def updates(g,seed,strength):
 rng=np.random.default_rng(seed)
 w=[t.copy()for t in START[2]];m=[t*0 for t in w];v=[t*0 for t in w]
 step=0;seen=set()
 for e in range(40):
  ij=sample(g,rng,e);ij=ij[rng.permutation(len(ij))]
  ri=rng.integers(0,len(P['X']),len(ij)*2).reshape(len(ij),2)
  for sel in np.array_split(np.arange(len(ij)),10):
   ii,jj=ij[sel].T;seen.update(ii.tolist());rr=ri[sel].ravel()
   x,y,base=[np.concatenate((C[k][ii,jj].reshape(-1,dim),P[k][rr].reshape(-1,dim)))for k,dim in [('X',80),('Y',26),('logits',26)]]
   k=5*len(sel)
   # Preserve high base confidence for the assigned class on the training sites.
   oi=np.arange(len(x));col=y.argmax(1)
   y[oi,col]=np.maximum(y[oi,col],expit(base[oi,col]))
   L,H,D=net(x,w,True)
   grad_logits=expit(L)-y
   diff=L[k:]-base[k:]
   grad_logits[k:]+=strength*diff
   grad_logits[k:]*=.5
   err=grad_logits/k
   dh=err@w[2].T*D
   grad=[x.T@dh,dh.sum(0),H.T@err,err.sum(0)]
   step+=1
   for j in range(4):
    grad[j]+=.003*(w[j]-START[2][j])
    m[j]*=.9;m[j]+=.1*grad[j];v[j]*=.999;v[j]+=.001*grad[j]**2
    w[j]-=.0003*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
  if e+1 in [5,10,20,40]:
   assert len(seen)==sum(len(ids)for vv in g.values()for ids in vv.values())
   yield e+1,w
def train(g,seed):
 hist=[];best=None
 for strength in [.01,.1]:
  for epoch,w in updates(g,seed,strength):
   for factor in [1.,.5,.2]:
    ww=[a+factor*(b-a)for a,b in zip(START[2],w)]
    m=metrics(*cached(ww,V),truth)
    entry=dict(seed=seed,reg=strength,epoch=epoch,blend=factor,val=m)
    hist.append(entry)
    key=(*guard(m),factor,epoch)
    if best is None or key>best:
     best,chosen,weights=key,entry,ww
 return chosen,weights,hist
def init():
 global C,P,V,F,truth
 C,V,F=map(read,['center','val','field'])
 public=[read(n)for n in ['public','aug0','aug1']]
 P={k:np.concatenate([v[k]for v in public]) for k in ['X','Y']}
 for d in [C,P]:d['logits']=net(d['X'].reshape(-1,80),START[2]).reshape(d['Y'].shape)
 truth=list(map(gold,sources()[1]))
def run(seed):
 s=np.full((20,26),np.nan);b=np.full((20,26,4),np.nan)
 out={}
 for fold in [1,2,3,0]:
  g=features(fold)
  chosen,w,hist=train(g,seed)
  out[str(fold)]={'winner':chosen,'candidates':hist}
  print(seed,fold,chosen['reg'],chosen['epoch'],chosen['blend'],guard(chosen['val']),flush=True)
  np.savez('work/p%d-%d.npz'%(seed,fold),*w)
  if fold:
   ii=[i for i,q in enumerate(field)if q['fold'+str(fold)]=='eval']
   s[ii],b[ii]=cached(w,{k:v[ii]for k,v in F.items()})
 assert np.isfinite(s).all()
 np.savez('work/protected%d.npz'%seed,s=s,b=b)
 out['field']=byfield(s,b);print(seed,out['field']['macro_joint'],out['field']['all20']['joint'],flush=True)
 dump('result/protect%d.json'%seed,out)
if __name__=='__main__':
 init()
 run(int(sys.argv[1]))
