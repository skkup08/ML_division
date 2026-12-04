from collect import *
from train import FOLDS
import csv
NAMES=[q['name_ko'] for q in json.load(open('classes.json'))]
NAMES[6]='랫풀다운';NAMES[23]='인클라인·디클라인 벤치프레스'
modelpath='out/equipment26_center_448.tflite'
def result(src,tag,idx,gt,p):
 classes={t[0]for t in gt}
 ids=np.argsort(-np.array(p['scores']),kind='stable')
 i=int(ids[0]);c=p['scores'][i];box=np.array(p['boxes'][i])
 ov=max([float(ious(box[None,:],q[1:])[0]) for q in gt if q[0]==i]+[0.])
 name=i in classes;loc=name and ov>=.5;show=c>=.25
 m=dict(top1=int(name),top3=int(bool(classes.intersection(ids[:3]))),joint=int(loc),name025=int(name and show),joint025=int(loc and show))
 return dict(split=src,model=tag,photo=idx,reference='|'.join(NAMES[j] for j in sorted(classes)),first=NAMES[i],second=NAMES[ids[1]],third=NAMES[ids[2]],score=c,left=box[0],top=box[1],right=box[2],bottom=box[3],match_iou=ov if gt else '',shown=int(show),**{k:v if gt else ''for k,v in m.items()})
def dump(name,rs):
 with open('out/'+name+'.csv','w',encoding='utf-8-sig',newline='')as f:
  q=csv.DictWriter(f,fieldnames=list(rs[0]));q.writeheader();q.writerows(rs)
def field():
 rr=[Runner(f) for f in ('448.tflite',modelpath)]
 rows=[]
 for i in lab:
  name=f'{i:02}.jpg';a=load_img('photos/'+name);truth=[lab[i]] if lab[i][0]!=None else []
  group='resubstitution' if i in rep else ('second_view' if truth else 'unlabeled')
  for tag,r in zip(['base','center'],rr):
   rows.append(result(group,tag,name,truth,r(a)))
  if i not in rep:continue
  _,l,t,rt,b=lab[i];h,w=a.shape[:2]
  for part,u in zip(['upper','middle','lower'],[.2,.5,.8]):
   x1=round(w*(l+.3*(rt-l)));x2=round(w*(l+.7*(rt-l)))
   y1=round(h*(t+(u-.15)*(b-t)));y2=round(h*(t+(u+.15)*(b-t)))
   source=a.copy();source[y1:y2,x1:x2]=114
   for tag,r in zip(['base','center'],rr):rows.append(result(part,tag,name,truth,r(source)))
 for n,held in enumerate(FOLDS):
  runner=Runner(f'work/fold{n}.tflite')
  for i in held:
   name=f'{i:02}.jpg';a=load_img('photos/'+name)
   base=next(r for r in rows if r['split']=='resubstitution' and r['model']=='base' and r['photo']==name)
   rows.append({**base,'split':'heldout_type'})
   rows.append(result('heldout_type','fold'+str(n),name,[lab[i]],runner(a)))
 dump('field',rows)
def validation():
 rr=[Runner(f) for f in ('448.tflite',modelpath)]
 rows=[]
 _,val,load=sources();assert len(val)==204
 for ix,r in enumerate(val):
  a=load(r);gt=[]
  for box in r['boxes']:
   x,y,w,h=box['xywh']
   gt.append([box['class_id'],x-w/2,y-h/2,x+w/2,y+h/2])
  for tag,runner in zip(['base','center'],rr):
   rows.append(result('val',tag,r['image_filename'],gt,runner(a)))
 dump('validation',rows)
def checks():
 a=read_weights()
 ws=[*a[:2],[v for v in np.load('work/center.npz').values()]]
 changes=sum(int(np.count_nonzero(x!=y)) for x,y in zip(a[2],ws[2]))
 actual=bytearray(Path(modelpath).read_bytes())
 from graph import b,cp
 for i in PARAMS[2]:
  data=slice(cp(i),cp(i)+4*int(np.prod(orig[i])))
  actual[data]=b[data]
 assert actual==b and changes>0
 ref=Runner('work/feature.tflite');final=Runner(modelpath)
 worst=0.;maxbox=0.
 for i in rep[:6]:
  raw=load_img('photos/%02d.jpg'%i)
  x,ps,bb,_=feat(ref,raw)
  manual=expit(np.concatenate([net(z,w) for z,w in zip(x,ws)]))
  out=final(raw)
  worst=max(worst,float(np.max(abs(manual.max(0)-out['scores']))))
  best=int(np.argmax(out['scores']))
  assert best==int(manual.max(0).argmax())
  maxbox=max(maxbox,float(np.abs(bb[manual[:,best].argmax()]-out['boxes'][best]).max()))
 assert worst<.0001 and maxbox<.0001
 Path('out/checks.json').write_text(json.dumps(dict(changed_parameters=changes,other_bytes_unchanged=True,test_ids=rep[:6],max_abs_score_difference=worst,max_abs_rank_one_box_difference=maxbox),indent=2))
if __name__=='__main__':
 import sys
 if sys.argv[1]=='field':checks();field()
 else:validation()
