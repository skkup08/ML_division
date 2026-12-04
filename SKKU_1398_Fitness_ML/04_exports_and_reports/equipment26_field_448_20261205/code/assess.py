from data import *
def cached(w,d):
 p=expit(net(d['X'].reshape(-1,80),w)).reshape(-1,196,26)
 k=p.argmax(1);n=np.arange(len(p))[:,None]
 score=p[n,k,np.arange(26)]
 return np.maximum(score,d['fixed']),np.where((score>d['fixed'])[:,:,None],d['Z'][n,k],d['boxes'])
def metrics(s,b,gts):
 from collections import Counter
 out=Counter(dict(n=len(gts),top1=0,top3=0,joint=0,correct_shown=0,wrong_shown=0,abstain=0,
                  joint_shown=0,chest_to_shoulder=0,shoulder_to_chest=0,leg_to_extension=0,chest_joint=0,leg_joint=0))
 assert len(gts)==len(s)==len(b)
 for a,z,gt in zip(s,b,gts):
  order=np.argsort(-a,kind='stable');k=int(order[0]);cs={c for c,_ in gt}
  ok=k in cs;show=a[k]>=.25
  joint=any(k==c and ious(z[k:k+1],box)[0]>=.5 for c,box in gt)
  out['joint']+=int(joint);out['top1']+=int(ok);out['top3']+=int(bool(cs.intersection(order[:3])))
  out['correct_shown' if show and ok else ('wrong_shown' if show else 'abstain')]+=1
  out['joint_shown']+=int(show and joint)
  out['chest_to_shoulder']+=int(4 in cs and k==7 and not ok);out['shoulder_to_chest']+=int(7 in cs and k==4 and not ok)
  out['leg_to_extension']+=int(14 in cs and k==13 and not ok)
  out['chest_joint']+=int(joint and k==4);out['leg_joint']+=int(joint and k==14)
 return dict(out)
def byfield(s,b):
 gs=[label(r) for r in field]
 def sub(ii):return metrics(s[ii],b[ii],[gs[i] for i in ii])
 reps=[i for i,r in enumerate(field)if int(r['view_representative'])]
 cls={str(k):sub([i for i in reps if gs[i][0][0]==k])for k in (6,14,20)}
 return dict(all20=sub(list(range(20))),rep9=sub(reps),macro_joint=float(np.mean([v['joint']/v['n'] for v in cls.values()])),by_class_reps=cls)
def direct(runner,imgs):
 results=[runner(im)for im in imgs]
 return np.array([x['scores']for x in results]),np.array([x['boxes']for x in results])
def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def original():
 fieldres={}
 for key,path in [('base448','448.tflite'),('app640','base.tflite'),('prev448','prev.tflite')]:
  r=Runner(path);s,b=direct(r,(load_img('photos/'+q['photo_id']+'.jpg')for q in field))
  np.savez('work/'+key+'field.npz',s=s,b=b)
  m=byfield(s,b);fieldres[key]=m;print(key,m['all20'],m['rep9']['joint'],m['macro_joint'],flush=True)
 dump('result/field_baselines.json',fieldres)
if __name__=='__main__':original()
