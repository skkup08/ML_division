"""Paired station-held-out experiments. No field predictions used to select epochs."""
from assess import *
from collections import defaultdict
START=read_weights()
def read(name):return dict(np.load('work/'+name+'.npz'))
def score(m):return (m['joint'],-m['wrong_shown'])
def features(fold,trial=False):
 group=defaultdict(lambda:defaultdict(list))
 for i,q in enumerate(active):
  allowed=q['fold'+str(fold)] if fold else q['final_fit']
  if allowed!=('trial_only'if trial else 'train'):continue
  assert q['pool']==('trial_only'if trial else 'core')
  group[q['station']][q['view_group']].append(i)
 return group
def sample(group,rng,e):
 # Equal station counts; rotate through view groups and frames regardless of burst size.
 out=[]
 for station,views in group.items():
  keys=sorted(views)
  for j,variant_id in enumerate(rng.permutation(10)):
   n=e*10+j;frames=views[keys[n%len(keys)]]
   out.append([frames[(n//len(keys))%len(frames)],int(variant_id)])
 return np.array(out,dtype=int)
def fit(fold,seed,trial):
 g=features(fold);extra=features(fold,True)if trial else {}
 held={q['station'] for q in field if fold and q['fold'+str(fold)]=='eval'}
 assert not (set(g)|set(extra)) & held
 rng=np.random.default_rng(seed);aux=np.random.default_rng(seed+1)
 w=[t.copy()for t in START[2]];m=[t*0 for t in w];v=[t*0 for t in w]
 history=[];best=None;step=0;seen=set()
 for e in range(20):
  ij=sample(g,rng,e);ij=ij[rng.permutation(len(ij))]
  ri=rng.integers(0,520,len(ij))
  splits=np.array_split(np.arange(len(ij)),10)
  bonus=sample(extra,aux,e)if trial else []
  for batch,sel in enumerate(splits):
   chosen=ij[sel].tolist()
   if trial:chosen.append(bonus[batch].tolist())
   ii,jj=np.array(chosen).T;seen.update(ii.tolist())
   x,y=[np.concatenate((C[k][ii,jj].reshape(-1,dim),P[k][ri[sel]].reshape(-1,dim)))for k,dim in [('X',80),('Y',26)]]
   weights=np.ones(len(x),'f4')
   if trial:weights[len(sel)*5:len(chosen)*5]=.25
   weights[len(chosen)*5:]=.5 # replay has twice as many sites per photo
   L,H,D=net(x,w,True);err=(expit(L)-y)*(weights[:,None]/(len(sel)*5))
   dz=(err @ w[2].T)*D
   grad=[x.T@dz,dz.sum(0),H.T@err,err.sum(0)]
   step+=1
   for j in range(4):
    grad[j]+=.003*(w[j]-START[2][j])
    m[j]*=.9;m[j]+=.1*grad[j];v[j]*=.999;v[j]+=.001*grad[j]**2
    w[j]-=.0003*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
  if e+1 in (5,10,20):
   met=metrics(*cached(w,V),truth)
   rec=dict(epoch=e+1,val=met);history.append(rec)
   if best is None or score(met)>score(best['val']):
    best=rec;selw=[p.copy() for p in w];count=len(seen)
 eligible={i for groups in [g,extra] for views in groups.values()for inds in views.values()for i in inds}
 assert eligible==seen and count==len(seen)
 entry=dict(seed=seed,fold=fold,trial=trial,train_count=count,**best,history=history)
 return entry,selw
def experiments():
 out={}
 for trial in (False,True):
  trials=[]
  for seed in [1398,1399,1400]:
   s=np.full((20,26),np.nan);b=np.full((20,26,4),np.nan)
   checkpoints=[]
   for fold in [1,2,3]:
    entry,w=fit(fold,seed,trial);ii=[i for i,q in enumerate(field) if q['fold'+str(fold)]=='eval']
    assert np.isnan(s[ii]).all()
    s[ii],b[ii]=cached(w,{k:v[ii]for k,v in F.items()})
    np.savez('work/w%d-%d-%d.npz'%(trial,seed,fold),*w)
    checkpoints.append(entry)
   assert np.isfinite(s).all()
   np.savez('work/cv%d-%d.npz'%(trial,seed),s=s,b=b)
   test=byfield(s,b)
   print(trial,seed,[(e['train_count'],e['epoch'],e['val']['joint'],e['val']['wrong_shown'])for e in checkpoints],test['macro_joint'],test['all20']['joint'],flush=True)
   trials.append(dict(seed=seed,checkpoints=checkpoints,field=test))
  out['trial'if trial else 'core']=trials
 dump('result/stations.json',out)
def final():
 best=None;runs=[]
 for seed in [1398,1399,1400]:
  ent,w=fit(0,seed,False);runs.append(ent)
  if best is None or score(ent['val'])>score(best['val']):
   best=ent;winner=w
 export('result/equipment26_field_448.tflite',START[:2]+[winner]);np.savez('work/winner.npz',*winner)
 dump('result/final.json',dict(winner=best,runs=runs))
 print('FINAL',best['seed'],best['epoch'],best['val'],flush=True)
if __name__=='__main__':
 C,P,V,F=map(read,['center','public','val','field'])
 truth=list(map(gold,sources()[1]))
 for d in [F,V]:
  sc,bb=cached(START[2],d)
  assert np.abs(sc-d['base']).max()<1e-4
  assert np.all(sc.argmax(1)==d['base'].argmax(1))
 assert metrics(V['base'],V['basebox'],truth)['joint']==186
 experiments()
 final()
