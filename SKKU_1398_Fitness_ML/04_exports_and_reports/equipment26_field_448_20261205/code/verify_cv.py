"""Cross-check aggregate station and view splits against actual TFLite calls."""
from adapter import *
verified={}
for mode in ('station','views'):
 ref=read('adapter'+mode)
 assign={}
 for station in set(q['station'] for q in field):
  for j,v in enumerate(sorted(set(q['view_group'] for q in field if q['station']==station))):
   assign[station,v]=j
 tests={}
 for i,q in enumerate(field):
  k=assign[q['station'],q['view_group']] if mode=='views' else next(j for j in [1,2,3]if q['fold'+str(j)]=='eval')
  tests.setdefault(k,[]).append(i)
 s=np.empty_like(ref["s"]);z=np.empty_like(ref["b"])
 for fold,ix in tests.items():
  p='work/verify%s%d.tflite'%(mode,fold)
  expand(p,list(read('adapter%s%d'%(mode,fold)).values()))
  s[ix],z[ix]=direct(Runner(p),(load_img('photos/'+field[i]['photo_id']+'.jpg')for i in ix))
 assert np.max(np.abs(s-ref['s']))<1e-4 and byfield(s,z)==byfield(ref['s'],ref['b'])
 assert (s.argmax(1)==ref['s'].argmax(1)).all()
 verified[mode]={'n':len(s),'max_score_error':float(np.max(abs(s-ref['s']))),'counts_equal':True}
dump("result/check_cv.json",verified)
