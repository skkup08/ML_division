import struct as st,numpy as np,hashlib
from pathlib import Path
b=bytearray(Path("448.tflite").read_bytes())
assert hashlib.sha256(b).hexdigest()=="b82eb74e29647cf3b65e790fcbcc68786bad7072e14d4ff96156fb0fac066f6d"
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
from scipy.special import expit
PARAMS=[(130,36,129,35),(120,26,119,25),(105,11,104,10)]
def read_weights():
 return [[np.frombuffer(b,dtype='f4',count=int(np.prod(orig[i])),offset=cp(i)).reshape(orig[i]).squeeze().T.copy() for i in group] for group in PARAMS]
def export(path,weights):
 ext=b.copy()
 for w,ids in zip(weights,PARAMS):
  for par,i in zip(w,ids):
   assert par.dtype==np.float32 and np.isfinite(par).all()
   data=par.T.tobytes()
   assert len(data)==4*np.prod(orig[i])
   ext[cp(i):cp(i)+len(data)]=data
 Path(path).write_bytes(ext)
def tapped(path):
 ext=b.copy()
 seq=vec(g,2)+[461,497,550,601,239,245]
 locat=loc(g,2)
 st.pack_into('<I',ext,locat,len(ext)-locat)
 ext.extend(st.pack('<'+'I'*(len(seq)+1),len(seq),*seq))
 Path(path).write_bytes(ext)
def net(X,par,grad=False):
 w,h,u,v=par
 z=X@w+h
 a=expit(z)
 y=z*a
 L=y@u+v
 if grad:return L,y,a+y*(1-a)
 return L
