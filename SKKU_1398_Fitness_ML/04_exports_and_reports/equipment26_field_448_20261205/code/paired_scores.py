"""Compare the same images; scores and ground truth stay in memory."""
import numpy as np

def outcomes(pred, truth):
    s,b = map(np.asarray,pred)
    assert s.shape==(len(truth),26) and b.shape==(len(truth),26,4)
    assert np.isfinite(s).all() and np.isfinite(b).all()
    ids = s.argmax(1)
    names = np.zeros(len(s),bool)
    hits = names.copy()
    for i,k in enumerate(ids):
        box = b[i,k]
        for c,other in truth[i]:
            if c!=k:
                continue
            names[i] = True
            other = np.asarray(other)
            cross = np.prod(np.maximum(np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2]),0))
            union = np.prod(box[2:]-box[:2])+np.prod(other[2:]-other[:2])-cross
            hits[i] |= cross/(union+1e-9)>=.5
    return s.max(1), names, hits

def at_count(scores, names, hits, n):
    # Expected error averaged over exact ties at the boundary; no labels select the order.
    if n==0:
        return dict(shown=0,wrong=0,wrong_or_misplaced=0)
    boundary = np.sort(scores)[-n]
    weight = (scores>boundary).astype(float)
    ties = scores==boundary
    weight[ties] = (n-weight.sum())/ties.sum()
    return dict(shown=n,wrong=round(float(weight@(~names)),5),
                wrong_or_misplaced=round(float(weight@(~hits)),5))

def compare(models, truth):
    obs = {k:outcomes(m,truth) for k,m in models.items()}
    counts = {'app_v3_count':int((obs['app640'][0]>=.25).sum()),
              'base448_count':int((obs['base448'][0]>=.25).sum()),
              '80pct':int(round(len(truth)*.8))}
    report = {}
    for model,(sc,name,hit) in obs.items():
        paired = {}
        for ref,(_,_,prior) in obs.items():
            if model==ref:
                continue
            paired[ref] = dict(fixed=int((hit & ~prior).sum()),lost=int((prior & ~hit).sum()))
        per_class = {}
        for c in sorted({c for row in truth for c,_ in row}):
            mask = np.array([any(label==c for label,_ in row) for row in truth])
            owned = (np.asarray(models[model][0]).argmax(1)==c)
            per_class[str(c)] = dict(n=int(mask.sum()),joint=int((mask & hit & owned).sum()))
        report[model] = dict(n=len(sc),top1=int(name.sum()),joint=int(hit.sum()),
            threshold_025=at_count(sc,name,hit,int((sc>=.25).sum())),
            same_coverage={k:at_count(sc,name,hit,n) for k,n in counts.items()},
            paired=paired,per_class=per_class)
    return report
