"""Additional devices from the labeled training partition; never mine val/test."""
import json, zipfile
from selective_data import *

FOCUS = (4,7,10,13,14,17,20,21,22,24)

def extra_sources():
    replay, val, test, load = sources()
    blocked = {r['duplicate_group'] for r in replay+val+test}
    with zipfile.ZipFile('0.zip') as z:
        manifest = json.loads(z.read('equipment26_min100_v2/manifest.json'))
    rng = np.random.default_rng(4398)
    out = []
    for c in FOCUS:
        pool = [r for r in manifest if r['split']=='train' and
                len(r['boxes'])==1 and r['boxes'][0]['class_id']==c]
        rng.shuffle(pool)
        n = 0
        for row in pool:
            group = row['duplicate_group']
            if group in blocked:
                continue
            blocked.add(group)
            out.append(row)
            n += 1
            if n == 60:
                break
    return out,load

def collect():
    rows,load = extra_sources()
    r = Runner('work/tap.tflite')
    records = []
    for i,q in enumerate(rows):
        a = load(q)
        c,box = gold(q)[0]
        for j in (0,4):
            v,b = variant(a,box,j,61398+i)
            x,t,s = example(r,v,[(c,b)])
            records.append((c,x,t,s))
    c,x,t,s = map(np.array,zip(*records))
    np.savez('work/extra.npz',c=c,X=x,need=t,state=s)
    print(len(rows),np.unique(s,return_counts=True))

if __name__=='__main__':
    collect()
