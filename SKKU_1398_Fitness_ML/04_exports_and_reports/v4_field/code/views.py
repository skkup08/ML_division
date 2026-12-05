"""Auxiliary known-station development evaluation; do not use to pick weights."""
import protect as learner
from learn import *
def known():
 learner.init()
 assigned={}
 for st in sorted({q['station'] for q in field}):
  vs=sorted({q['view_group']for q in field if q['station']==st})
  for j,v in enumerate(vs):assigned[(st,v)]=j
 bins=lambda q: assigned.get((q['station'],q['view_group']),-1)
 s=np.full((len(field),26),np.nan);b=np.full((len(field),26,4),np.nan)
 records=[]
 for fold in sorted(set(assigned.values())):
  train=features(0)
  for (st,v),j in assigned.items():
   if j==fold:del train[st][v]
  selected,weights,hist=learner.train(train,1398)
  ii=[i for i,q in enumerate(field)if bins(q)==fold]
  s[ii],b[ii]=cached(weights,{k:v[ii] for k,v in learner.F.items()})
  records.append(dict(fold=fold,eval_count=len(ii),selected=selected))
 assert np.isfinite(s).all()
 np.savez('work/views.npz',s=s,b=b)
 dump('result/known_views.json',dict(runs=records,field=byfield(s,b)))
 print('known',byfield(s,b)['all20'])
if __name__=='__main__':known()
