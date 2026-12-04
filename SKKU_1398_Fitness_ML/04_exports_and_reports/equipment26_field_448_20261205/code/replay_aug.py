"""Extra views exclusively from the existing training split."""
from data import *
def generate():
 replay,_,_,load=sources()
 r=Runner('work/tap.tflite')
 for aug in [0,1]:
  entries=[]
  for n,q in enumerate(replay):
   src=load(q);gt=gold(q)
   # Use one common spatial transform for the photo and every annotation.
   j=(1+n%9) if aug==0 else 4
   a,first=variant(src,gt[0][1],j,20130+aug*1024+n)
   truth=[(gt[0][0],first)]
   for c,box in gt[1:]:
    _,bb=variant(src,box,j,20130+aug*1024+n);truth.append((c,bb))
   if aug and n%2==0:
    a=np.ascontiguousarray(a[::-1,::-1])
    truth=[(c,1-box[[2,3,0,1]])for c,box in truth]
   xs,p,z,_=feat(r,a);entries.append(sites(xs,p,z,truth,True))
  X,Y=map(np.array,zip(*entries));np.savez(f'work/aug{aug}.npz',X=X,Y=Y)
if __name__=='__main__':generate()
