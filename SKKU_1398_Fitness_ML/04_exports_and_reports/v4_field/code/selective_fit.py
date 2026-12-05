"""Supervise aligned errors only. Refit each split before predicting its holdout."""
from adapter import (np, protect, expit, START, expand, read, features, filters, cached,
                     metrics, field, active, label, dump, Path)
from paired_scores import outcomes, at_count
import sys

def splits(mode):
    if mode=='all':
        yield 0,features(0),[]
        return
    fold = {}
    if mode=='views':
        for st in sorted({q['station'] for q in field}):
            views = sorted({q['view_group'] for q in field if q['station']==st})
            for i,v in enumerate(views):
                fold[st,v] = i
    for k in (sorted(set(fold.values())) if mode=='views' else [1,2,3]):
        if mode=='station':
            g = features(k)
            ix = [i for i,q in enumerate(field) if q['fold'+str(k)]=='eval']
            assert all(field[i]['station'] not in g for i in ix)
        else:
            g = features(0)
            for (st,v),j in fold.items():
                if j==k:
                    del g[st][v]
            ix = [i for i,q in enumerate(field) if fold[q['station'],q['view_group']]==k]
        ids = [j for vs in g.values() for js in vs.values() for j in js]
        train = {active[j]['sha256'] for j in ids}
        assert not train.intersection(field[i]['sha256'] for i in ix)
        assert all(field[i]['view_group'] not in g.get(field[i]['station'],{}) for i in ix)
        yield k,g,ix

def assemble(U,bias,coef):
    w,h,u,v = START[2]
    return [a.astype('f4') for a in (
        np.column_stack((w,U,U)),np.r_[h,bias,bias-8],np.vstack((u,coef,-coef)),v)]

def bounded(x,U,bias):
    a = x@U+bias
    return a*expit(a)-(a-8)*expit(a-8)

def center_inputs(g):
    x,c,y,mass,Q,W,xm,cids = filters(g)
    ids = [i for vs in g.values() for indices in vs.values() for i in indices]
    assert np.allclose(T['X'][ids].reshape(-1,80),x)
    need = T['need'][ids].ravel()
    return x,c,mass,Q,W,xm,cids,need

def selective(g,penalty=None):
    # Matched control: identical filters, grid, regularization and model selection
    # to adapter.py. The only change is the requested logit correction.
    x,c,mass,Q,W,xm,classes,need = center_inputs(g)
    U = W*10
    for off in (.35,.60,.85):
        bias = -xm@U - 10*off
        H,R = (bounded(a,U,bias) for a in (x,Q))
        coef = np.zeros((len(classes),26))
        for k in sorted(set(c)):
            cols = np.flatnonzero(classes==k)
            D,A = H[:,cols],R[:,cols]
            preserve = A.T@A if penalty is None else A.T@(penalty[:,None]*A)
            M = D.T@(mass[:,None]*D)+2*preserve/len(Q)+.005*np.eye(len(cols))
            coef[cols,k] = np.clip(np.linalg.solve(M,D.T@(mass*need*(c==k))),0,2)
        for scale in (1.,.75,.5):
            yield off,scale,assemble(U,bias,coef*scale)

def enriched(g):
    # Learn one shared direction per class from *aligned errors*, in both
    # center and additional train examples. The view filters retain local detail.
    x,c,mass,Q,W,xm,classes,need = center_inputs(g)
    xx = E['X'].reshape(-1,80)
    nn = E['need'].ravel()
    extra_w = np.where(nn>0,4.,1.)
    extra_w /= extra_w.sum()
    all_x = np.concatenate((x,xx))
    y = np.r_[c,np.repeat(E['c'],5)]
    wt = np.r_[mass,extra_w]
    needed = np.r_[need,nn]
    ids = np.unique(y[needed>0])
    flag = (y[:,None]==ids) & (needed[:,None]>0)
    u,q = all_x-xm,Q-xm
    A = u.T@(u*wt[:,None]) + q.T@q/len(q)+.05*np.eye(80)
    shared = np.linalg.solve(A,u.T@(wt[:,None]*flag))
    frequency = (wt[:,None]*flag).sum(0)
    mean = ((u@shared)*wt[:,None]*flag).sum(0)/frequency
    shared /= np.maximum(mean,.08)
    U = np.column_stack((W,shared))*10
    classes = np.r_[classes,ids]
    for off in (.35,.60,.85):
        bias = -xm@U - 10*off
        H,R = (bounded(a,U,bias) for a in (all_x,Q))
        coef = np.zeros((len(classes),26))
        for k in ids:
            cols = np.flatnonzero(classes==k)
            D,A = H[:,cols],R[:,cols]
            M = D.T@(wt[:,None]*D)+2*(A.T@A)/len(Q)+.005*np.eye(len(cols))
            coef[cols,k] = np.clip(np.linalg.solve(M,D.T@(wt*needed*(y==k))),0,2)
        for scale in (1.,.75,.5):
            yield off,scale,assemble(U,bias,coef*scale)

def fit(g,method,mode,k):
    winner = None
    changes = 0
    if method=='guarded':
        from replay_guard import protection
        penalty,changes = protection(g,mode,k,protect.P['X'].reshape(-1,80))
        gen = selective(g,penalty)
    else:
        gen = selective(g) if method=='selective' else enriched(g)
    for off,scale,w in gen:
        m = metrics(*cached(w,protect.V),protect.truth)
        key = (*protect.guard(m),scale,off)
        if winner is None or key > winner[0]:
            winner = (key,w,dict(offset=off,scale=scale,validation=m))
    if method=="guarded":
        winner[2]["local_reversals"] = changes
    return winner[1:]

def run(method):
    global T,E
    if method not in ('selective','enriched','camera','guarded'):
        raise ValueError(method)
    protect.init()
    T = read('targets')
    if method in ('enriched','camera'):
        E = read('extra')
        if method=='camera':
            a = read('camera')
            E = {k:np.concatenate((v,a[k])) for k,v in E.items()}
    summary = {}
    for mode in ('all','station','views'):
        s = np.full((len(field),26),np.nan)
        b = np.full((len(field),26,4),np.nan)
        settings = []
        for k,g,ix in splits(mode):
            w,details = fit(g,method,mode,k)
            settings.append(dict(fold=k,**details))
            np.savez(f'work/{method}_{mode}{k}.npz',*w)
            if mode=='all':
                expand(f'work/{method}.tflite',w)
            else:
                assert np.isnan(s[ix]).all()
                s[ix],b[ix] = cached(w,{key:v[ix] for key,v in protect.F.items()})
        summary[mode] = dict(settings=settings)
        if mode!='all':
            assert np.isfinite(s).all() and np.isfinite(b).all()
            np.savez(f'work/{method}_{mode}.npz',s=s,b=b)
            summary[mode]['heldout'] = metrics(s,b,list(map(label,field)))
        print(method,mode,summary[mode].get('heldout',settings[0]),flush=True)
    dump('result/'+method+'.json',summary)

if __name__=='__main__':
    run(sys.argv[1])
