"""Use only the train partition for correction targets. Keep private caches local."""
from data import (np, Runner, load_img, sources, feat, label, gold, ious, active, variant)
from scipy.special import logit
import sys

def assignment(pred, gt):
    k = int(np.argmax(pred['scores']))
    candidates = [(ious(np.asarray(pred['boxes'])[k:k+1], b)[0], c, b) for c,b in gt]
    if any(i >= .5 and c == k for i,c,b in candidates):
        return 'preserve', k, None
    matched = [(c,b) for i,c,b in candidates if i >= .5]
    if len(matched) != 1:
        return 'unmatched', k, None
    return 'correct', k, matched[0]

def supervision(raw, gt, p, z, pick, margin=.6):
    status, k, match = assignment(raw, gt)
    need = np.zeros(len(pick), 'f4')
    if status != 'correct':
        return status, need
    c, box = match
    where = ious(z[pick], box) >= .5
    top = logit(np.clip(raw['scores'][k], 1e-6, 1-1e-6))
    right = logit(np.clip(p[pick, c], 1e-6, 1-1e-6))
    # No absolute confidence floor. Do not force the screen to show a name.
    need[where] = np.clip(top + margin - right[where], 0, 10)
    return status, need

def example(r, img, gt):
    xs, p, z, raw = feat(r, img)
    x, p, z = xs[-1], p[-196:], z[-196:]
    overlap = np.max([ious(z, b) for _,b in gt], axis=0)
    pick = np.argsort(-(overlap+.027*np.log(1e-5+p.max(1))))[:5]
    state, need = supervision(raw,gt,p,z,pick)
    return x[pick], need, state

def center():
    r = Runner('work/tap.tflite')
    xs = np.zeros((len(active),10,5,80),'f4')
    need = np.zeros((len(active),10,5),'f4')
    state = np.full((len(active),10),'excluded',dtype='U10')
    for i,q in enumerate(active):
        if q['pool']!='core':
            continue
        a = load_img('photos/'+q['photo_id']+'.jpg')
        c,box = label(q)[0]
        for j in range(10):
            v,b = variant(a,box,j,1398+i*100+j)
            xs[i,j],need[i,j],state[i,j] = example(r,v,[(c,b)])
    np.savez('work/targets.npz',X=xs,need=need,state=state)
    print(np.unique(state,return_counts=True), flush=True)

if __name__=='__main__':
    center()
