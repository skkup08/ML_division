"""Learn an additive, bounded class correction using only labeled training data.
Each new channel pair implements silu(z) - silu(z - 8). The original
two layers are kept, and the extra channels share their operators."""
import protect
from learn import *
def expand(path,w):
 ext=b.copy();size=w[0].shape[1]
 assert size>80
 for i,axis in [(105,0),(11,0),(104,3),(551,3),(552,3),(553,3)]:
  assert orig[i][axis]==80 and not vec(t[i],7)
  st.pack_into('<i',ext,target(t[i],0)+4+axis*4,size)
 for par,i in zip(w[:3],PARAMS[2][:3]):
  assert par.dtype==np.float32 and np.isfinite(par).all()
  assert sum(1 for ptr in t if loc(ptr,2)and n(loc(ptr,2))==n(loc(t[i],2)))==1
  k=loc(buf[n(loc(t[i],2))],0);data=par.T.tobytes()
  ext.extend(bytes((-(len(ext)+4))%16))
  st.pack_into('<I',ext,k,len(ext)-k)
  ext.extend(st.pack('<I',len(data))+data)
 assert np.array_equal(w[3],START[2][3])
 Path(path).write_bytes(ext)
def filters(groups):
 # Equal total contribution per station, then view, then frame.
 ix=[];cs=[];mass=[];view=[]
 for st,vs in groups.items():
  for v,ixs in vs.items():
   for i in ixs:
    ix.append(i);cs.append(label(active[i])[0][0])
    mass.append(1/(len(vs)*len(ixs)*len(groups)))
    view.append((st,v))
 x=protect.C['X'][ix].reshape(-1,80).astype('f8')
 y=protect.C['Y'][ix].reshape(-1,26)
 weights=np.repeat(np.array(mass)/50,50)
 c=np.repeat(cs,50)
 # ridge regression to center class and view indicators, with zero correction
 # targets on replay features. This estimates discriminating directions.
 class_features=np.eye(26)[c][:,sorted(set(c))]
 views=sorted(set(view))
 view_features=np.eye(len(views))[np.repeat([views.index(k) for k in view],50)]
 target=np.concatenate((class_features,view_features),axis=1)
 class_ids=np.r_[sorted(set(c)),[cs[view.index(k)]for k in views]]
 okay=(y[np.arange(len(y)),c]>=.20)
 Q=protect.P['X'].reshape(-1,80).astype('f8')
 xm=Q.mean(0);u=x-xm;q=Q-xm
 A=u.T@(u*weights[:,None])+q.T@q/len(q)+.05*np.eye(80)
 W=np.linalg.solve(A,u.T@(weights[:,None]*target*okay[:,None]))
 # Normalize for station frequency. Bound the denominator on tiny datasets.
 active_mean=((u@W)*target*weights[:,None]).sum(0)/(target*weights[:,None]).sum(0)
 W/=np.maximum(active_mean,.08)
 return x,c,y,weights,Q,W,xm,class_ids
def candidates(g):
 x,c,y,mass,Q,W,xm,cids=filters(g)
 original=START[2];z0=net(x.astype('f4'),original)
 # Positive regression targets (SiLU tails can be negative). Keep unchanged
 # classes without labeled center examples.
 I=np.arange(len(c));strong=(y[I,c]>=.20)
 required=np.maximum(0,np.maximum(2.25,z0.max(1)+1.25)-z0[I,c])
 required=np.minimum(required,13)*strong
 for offset in [.35,.60,.85]:
  U=W*10;bias=-xm@U-10*offset
  def bounded(x):
   u=x@U+bias;return u*expit(u)-(u-8)*expit(u-8)
  H=bounded(x);R=bounded(Q)
  values=np.zeros((len(cids),26))
  for k in sorted(set(c)):
   cols=np.where(cids==k)[0];D=H[:,cols];T=R[:,cols]
   A=D.T@(mass[:,None]*D)+T.T@T*(2/len(T))+.005*np.eye(len(cols))
   coef=np.linalg.solve(A,D.T@(mass*required*(c==k)))
   values[cols,k]=np.clip(coef,0,2)
  for scale in [1.,.75,.5]:
   w=[np.column_stack((original[0],U,U)),np.r_[original[1],bias,bias-8],np.vstack((original[2],scale*values,-scale*values)),original[3]]
   w=[a.astype('f4')for a in w]
   yield offset,scale,w
def fit_adapter(g):
 best=None;hist=[]
 for off,scale,w in candidates(g):
  m=metrics(*cached(w,protect.V),protect.truth)
  key=(*protect.guard(m),scale,off)
  item=dict(offset=off,scale=scale,val=m)
  hist.append(item)
  if best is None or key>best:best=key;ret=(w,item)
 return (*ret,hist)
def groupcv(mode):
 assign={}
 if mode=='views':
  for station in sorted(set(q['station']for q in field)):
   for j,v in enumerate(sorted(set(q['view_group']for q in field if q['station']==station))):
    assign[station,v]=j
  folds=sorted(set(assign.values()))
 else:folds=[1,2,3]
 S=np.full((20,26),np.nan);B=np.full((20,26,4),np.nan);entries=[]
 for fold in folds:
  if mode=='views':
   g=features(0)
   for (station,v),j in assign.items():
    if j==fold:del g[station][v]
   ix=[i for i,q in enumerate(field)if assign[q['station'],q['view_group']]==fold]
  else:
   g=features(fold)
   ix=[i for i,q in enumerate(field)if q['fold'+str(fold)]=='eval']
  for i in ix:
   assert field[i]['view_group'] not in g.get(field[i]['station'],{})
   if mode=='station':assert field[i]['station'] not in g
  w,item,hist=fit_adapter(g);S[ix],B[ix]=cached(w,{k:a[ix]for k,a in protect.F.items()})
  np.savez('work/adapter%s%d.npz'%(mode,fold),*w)
  entries.append(dict(fold=fold,winner=item,history=hist))
 np.savez('work/adapter'+mode+'.npz',s=S,b=B)
 assert np.isfinite(S).all()
 res=byfield(S,B);print(mode,res['all20'],res['macro_joint'],flush=True)
 return dict(runs=entries,field=res)
def main():
 protect.init()
 w,sel,hist=fit_adapter(features(0))
 np.savez('work/adapter.npz',*w)
 expand('work/adapter.tflite',w)
 print('adapter',sel,'width',len(w[1]),flush=True)
 results={'final':dict(winner=sel,history=hist)}
 for mode in ['station','views']:results[mode]=groupcv(mode)
 dump('result/adapter.json',results)
if __name__=='__main__':main()
