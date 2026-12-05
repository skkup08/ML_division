import csv,json
from pathlib import Path
from collections import defaultdict
metrics=['top1','top3','joint','shown','name025','joint025']
def records():
 allrows=[]
 for file in ('field','validation'):
  if Path('out/'+file+'.csv').exists():allrows+=list(csv.DictReader(open('out/'+file+'.csv',encoding='utf-8-sig')))
 parts=defaultdict(lambda:defaultdict(dict))
 for r in allrows:
  model='after' if r['model']!='base' else 'before'
  part=parts[r['split']][model]
  assert r['photo'] not in part
  part[r['photo']]=r
 return parts
parts=records()
def summary():
 results={}
 for key,group in parts.items():
  if key=='unlabeled':continue
  a=group['before'];b=group['after'];assert a.keys()==b.keys()
  s=results[key]={'n':len(a)}
  for m in metrics:
   t=sum(int(r[m])for r in a.values());u=sum(int(r[m])for r in b.values())
   gain=[i for i in a if int(a[i][m])<int(b[i][m])]
   loss=[i for i in a if int(a[i][m])>int(b[i][m])]
   assert u-t==len(gain)-len(loss)
   s[m]=dict(before=t,after=u,gained=gain,lost=loss)
 return results
S=summary()
if __name__=='__main__':
 for key,s in S.items():
  print(key,s['n'],*[f"{m}: {s[m]['before']}→{s[m]['after']}" for m in metrics])
 if 'val' in S and 'heldout_type' in S:
  assert S['val']['top1']['before']==189 and S['val']['joint']['before']==186
  Path("out/summary.json").write_text(json.dumps(S,ensure_ascii=False,indent=2))
 for key in ['second_view','heldout_type','resubstitution']:
  for i,a in parts[key]['before'].items():
   b=parts[key]['after'][i]
   if key=='second_view' or (key=='heldout_type' and a['top1']!=b['top1']) or (key=='resubstitution' and b['joint025']!='1'):
    print(key,i,a['reference'],a['first'],b['first'],round(float(b['score']),3),round(float(b['match_iou']),3))
