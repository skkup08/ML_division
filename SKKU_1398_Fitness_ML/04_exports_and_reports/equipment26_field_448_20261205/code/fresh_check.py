"""Offline evaluation in the same private working directory as selective_eval."""
from pathlib import Path
import csv,hashlib,sys
from datetime import date
import numpy as np
from selective_eval import locked,compare
from assess import Runner,dump,load_img,rows as historical,core

def manifest(path):
    root=Path(path).resolve().parent
    known={q['sha256'] for q in historical}
    seen={q['station'] for q in core}
    records=[]
    with open(path,encoding='utf-8-sig') as source:
        for row in csv.DictReader(source):
            p=(root/row['file']).resolve()
            if not p.is_relative_to(root) or not p.is_file():
                raise ValueError('Image must exist under the manifest folder')
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            if digest in known:
                raise ValueError('Repeated image or known original')
            known.add(digest)
            station=row['station'].strip()
            if not station:
                raise ValueError('Missing physical station ID')
            date.fromisoformat(row['date'])
            c=int(row['yolo_id'])
            b=np.array([float(row[f]) for f in ('x_min','y_min','x_max','y_max')])
            if not (0<=c<26 and (b>=0).all() and (b<=1).all() and (b[:2]<b[2:]).all()):
                raise ValueError('Check the class ID and normalized xyxy box')
            if row['occluded'] not in ('0','1'):
                raise ValueError('Use 0 or 1 for occluded')
            records.append((p,[(c,b)],station in seen,row['occluded']=='1',station,row['date']))
    if not records:
        raise ValueError('Empty manifest')
    return records

def evaluate(records):
    files=dict(app640='base.tflite',base448='448.tflite',old448='old.tflite',new448=locked()['path'])
    out={}
    for k,v in files.items():
        r=Runner(v)
        preds=[r(load_img(p[0])) for p in records]
        out[k]=tuple(np.array([p[x] for p in preds]) for x in ('scores','boxes'))
    subsets={'all':list(range(len(records)))}
    for j,tag in [(2,('unseen','seen')),(3,('clear','occluded'))]:
        for value in (False,True):
            subsets[tag[value]]=[i for i,r in enumerate(records) if r[j]==value]
    result={}
    for group,ids in subsets.items():
        if not ids: continue
        models={k:(a[ids],b[ids]) for k,(a,b) in out.items()}
        result[group]=dict(stations=len({records[i][4] for i in ids}),
                           days=len({records[i][5] for i in ids}),
                           scores=compare(models,[records[i][1] for i in ids]))
    return result

if __name__=='__main__':
    dump('result/fresh.json',evaluate(manifest(sys.argv[1])))
