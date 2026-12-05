"""Stress test on one synthetic occlusion per internal test image, after locking."""
from selective_eval import locked,pair,compare
from assess import Runner,sources,dump,direct,np,gold
import sys

def covered(a,box,seed):
    rng=np.random.default_rng(seed)
    wh=np.array(a.shape[:2][::-1])
    span=box[2:]-box[:2]
    start=box[:2]+rng.uniform(0,1-np.sqrt(.1),2)*span
    end=start+np.sqrt(.1)*span
    x,y=np.clip(np.rint(start*wh).astype(int),0,wh)
    xx,yy=np.clip(np.rint(end*wh).astype(int),0,wh)
    v=a.copy()
    v[y:yy,x:xx]=114
    return v

if __name__=='__main__':
    file=locked()['path']
    name=sys.argv[1]
    files=dict(app640='base.tflite',base448='448.tflite',old448='old.tflite',new448=file)
    _,_,test,load=sources()
    if name=='report':
        models={key:pair(key+'_covered') for key in files}
        dump('result/covered.json',compare(models,list(map(gold,test))))
    else:
        images=(covered(load(q),gold(q)[0][1],81398+i) for i,q in enumerate(test))
        s,b=direct(Runner(files[name]),images)
        np.savez('work/'+name+'_covered.npz',s=s,b=b)
