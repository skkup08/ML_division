"""Identify old-v4 regressions on the *training* replay for each fold separately."""
from adapter import read,START,net
from collect import sources
import numpy as np

def protection(groups,mode,key,Q):
    oldname='adapter' if mode=='all' else 'adapter'+mode+str(key)
    ref=list(read(oldname).values())
    # Use only the corresponding held-out fit; released v4 has seen the folds.
    before=net(Q.astype('f4'),START[2]).reshape(-1,10,26)
    after=net(Q.astype('f4'),ref).reshape(-1,10,26)
    rows=sources()[0]*3  # public, aug0, aug1
    assert len(rows)==len(before)
    weights=np.ones((len(rows),10))
    changes=0
    for i,r in enumerate(rows):
        true={b['class_id'] for b in r['boxes']}
        if len(true)!=1:
            continue
        c=next(iter(true))
        # A local reversal among sampled locations, not necessarily an image error.
        if (before[i].max(0).argmax()==c and after[i].max(0).argmax()!=c):
            weights[i,:]=8.
            changes+=1
    return weights.ravel(),changes
