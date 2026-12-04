from pathlib import Path
from PIL import Image,ImageOps
import ctypes as c,numpy as np, time,hashlib,json,sys
P,I,S=c.c_void_p,c.c_int,c.c_char_p
assert hashlib.sha256(Path('lite.so').read_bytes()).hexdigest()=='48cd6b9a5ec4f5eb564109e70077aaf7d1849b623a9ed70323d67de9038eeddc'
lib=c.CDLL('./lite.so')
def fun(n,t,*args):
 x=getattr(lib,'TfLite'+n);x.restype=t;x.argtypes=args;return x
ver=fun('Version',S);print(ver())
model=fun('ModelCreateFromFile',P,S)
opt=fun('InterpreterOptionsCreate',P)
threads=fun('InterpreterOptionsSetNumThreads',None,P,I)
inter=fun('InterpreterCreate',P,P,P)
runner=fun('InterpreterGetSignatureRunner',P,P,S)
resize=fun('SignatureRunnerResizeInputTensor',I,P,S,P,I)
alloc=fun('SignatureRunnerAllocateTensors',I,P)
invoke=fun('SignatureRunnerInvoke',I,P)
it=fun('SignatureRunnerGetInputTensor',P,P,S)
ot=fun('SignatureRunnerGetOutputTensor',P,P,S)
cin=fun('TensorCopyFromBuffer',I,P,P,c.c_size_t)
cout=fun('TensorCopyToBuffer',I,P,P,c.c_size_t)
dims=fun('TensorNumDims',I,P)
dim=fun('TensorDim',I,P,I)
def check(x):
 if x: raise RuntimeError(x)
class Runner:
 def __init__(self,path):
  self.m=model(path.encode());self.o=opt();threads(self.o,2)
  self.ctx=inter(self.m,self.o)
  self.r=runner(self.ctx,b'rank');assert self.r
 def __call__(self,a):
  a=np.ascontiguousarray(a,dtype='u1');r=self.r
  t=time.perf_counter()
  check(resize(r,b'image',(I*4)(1,*a.shape),4));check(alloc(r))
  check(cin(it(r,b'image'),a.ctypes.data,a.nbytes));check(invoke(r))
  out=[]
  for key,shape in [(b'class_scores',(26,)),(b'best_boxes',(26,4))]:
   p=ot(r,key);assert p and tuple(dim(p,i) for i in range(dims(p)))==shape
   b=np.empty(shape,'f4');check(cout(p,b.ctypes.data,b.nbytes));out.append(b)
  ms=(time.perf_counter()-t)*1000
  sc,bb=out
  assert np.all((sc>=0)&(sc<=1)) and np.all((bb>=0)&(bb<=1)) and np.all(bb[:,:2]<=bb[:,2:])
  return dict(scores=sc.tolist(),boxes=bb.tolist(),time_ms=ms)
def main():
 rs={n:Runner(file) for n,file in [('640','base.tflite'),('512','512.tflite'),('448','448.tflite')]}
 for n,r in rs.items():
  for shape in [(300,180),(320,640),(640,640)]:r(np.zeros((*shape,3),'u1'))
  print(n,'OK')
 if len(sys.argv)==1:return
 files=[f for f in sorted(Path(sys.argv[1]).rglob('*')) if f.suffix.lower() in ('.jpg','.jpeg','.png','.webp','.bmp','.jfif')]
 out={}
 for ix,f in enumerate(files):
  with Image.open(f) as im:a=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
  entry=dict(shape=list(a.shape),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
  for n in np.roll(list(rs),ix%len(rs)):entry[str(n)]=rs[n](a)
  out[str(f)]=entry
  if ix%20==0:print(ix+1,'/',len(files),flush=True)
 Path('results.json').write_text(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
