import struct as st,numpy as np,hashlib
from pathlib import Path
b=bytearray(Path('base.tflite').read_bytes())
assert hashlib.sha256(b).hexdigest()=='ac877852b8bc52f554b478d9e0976569aeaa9b3e377e482e49b81f80cbeb92cd'
def n(p,k='i'):return st.unpack_from('<'+k,b,p)[0]
def loc(t,i):
 v=t-n(t);x=4+2*i
 return t+n(v+x,'H') if n(v,'H')>x and n(v+x,'H') else 0
def target(t,i):
 a=loc(t,i)
 return a+n(a) if a else 0
def vec(t,i):
 a=target(t,i)
 return list(st.unpack_from('<'+str(n(a))+'i',b,a+4)) if a else []
def tabs(t,i):return [target(t,i)+4+j*4+x for j,x in enumerate(vec(t,i))]
root=n(0);g=tabs(root,1+1)[0];t=tabs(g,0);buf=tabs(root,4)
def cp(i):return target(buf[n(loc(t[i],2))],0)+4
def put(p,nums):st.pack_into('<'+str(len(nums))+'i',b,p,*nums)
orig=[vec(p,0) for p in t]
for s,sha in [(448,'b82eb74e29647cf3b65e790fcbcc68786bad7072e14d4ff96156fb0fac066f6d'),(512,'69977c3b342b15e2f59d0135c506a27f4c82a3d82ad277ce1f0fe528f540303c')]:
 b=bytearray(Path('base.tflite').read_bytes())
 spatial={640//k+j:s//k+j for k in (1,2,4,8,16,32) for j in (0,2)}
 sites={a:a*s*s//640**2 for a in (400,1600,6400,8400)}
 def edit(sh):
  a=[sites.get(x,x) for x in sh]
  if len(sh)==4:
   if sh[1]==sh[2] and sh[1] in spatial:a[1]=a[2]=spatial[sh[1]]
   elif sh[2]==sh[3] and sh[2] in spatial:a[2]=a[3]=spatial[sh[2]]
  return a
 for i in [212,220]+list(range(256,620)):
  if orig[i]!=edit(orig[i]):put(target(t[i],0)+4,edit(orig[i]))
 put(cp(186),[s]);st.pack_into('<f',b,cp(194),s)
 for i in [195,197,202,*range(203,212),225]:
  sh=[n(cp(i)+4*j) for j in range(orig[i][0])]
  put(cp(i),edit(sh))
 for i in (218,219):put(cp(i),[n(cp(i))*s//640]*2)
 xy=[];sc=[]
 for k in [8,16,32]:
  l=s//k
  xy.append(np.indices((l,l),dtype='f4')[::-1].reshape(2,-1)+.5);sc.append(np.full((1,l*l),k,dtype='f4'))
 for i,z in [(212,sc),(220,xy)]:
  x=cp(i);size=n(x-4);d=np.concatenate(z,axis=1).tobytes()
  put(x-4,[len(d)]);b[x:x+size]=d+bytes(size-len(d))
 assert hashlib.sha256(b).hexdigest()==sha
 Path(str(s)+'.tflite').write_bytes(b)
 print('verified',s)
