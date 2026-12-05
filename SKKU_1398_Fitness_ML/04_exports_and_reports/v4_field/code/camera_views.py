"""Train-only perturbation of the auxiliary data. These are not new field photos."""
from extra_data import extra_sources
from selective_data import *
from PIL import Image,ImageFilter

def camera(a, box, seed):
    # Change framing without reflecting/cropping the equipment and retain
    # normalized coordinates after placement. Avoid black border cues.
    rng = np.random.default_rng(seed)
    h,w = a.shape[:2]
    im = Image.fromarray(a)
    cw,ch = 420,560
    if w>1.3*h:
        cw,ch = ch,cw
    ratio = rng.uniform(.83,.98)*min(ch/h,cw/w)
    rh,rw = max(1,round(ratio*h)),max(1,round(ratio*w))
    dx,dy = rng.integers(0,cw-rw+1),rng.integers(0,ch-rh+1)
    canvas = im.resize((cw,ch)).filter(ImageFilter.GaussianBlur(28))
    canvas.paste(im.resize((rw,rh)),(int(dx),int(dy)))
    box = (box*np.tile([rw,rh],2)+np.tile([dx,dy],2))/np.tile([cw,ch],2)
    a = np.array(canvas,np.float32)*rng.uniform(.55,1.)*rng.uniform(.75,1.15,(1,1,3))
    side = np.sqrt(rng.uniform(.07,.15))
    start = box[:2] + (box[2:]-box[:2])*rng.uniform(0,1-side,2)
    end = start + side*(box[2:]-box[:2])
    x,y = (start*[cw,ch]).astype(int)
    xx,yy = (end*[cw,ch]).astype(int)
    a[y:yy,x:xx] = rng.integers(45,180,(1,1,3))
    return np.clip(a,0,255).astype('u1'),box

if __name__=='__main__':
    extra,load=extra_sources()
    r=Runner('work/tap.tflite')
    records=[]
    for i,q in enumerate(extra):
        c,box=gold(q)[0]
        v,b=camera(load(q),box,5398+i)
        x,t,s=example(r,v,[(c,b)])
        records.append((c,x,t,s))
    c,x,t,s=map(np.array,zip(*records))
    np.savez('work/camera.npz',c=c,X=x,need=t,state=s)
    print(np.unique(s,return_counts=True))
