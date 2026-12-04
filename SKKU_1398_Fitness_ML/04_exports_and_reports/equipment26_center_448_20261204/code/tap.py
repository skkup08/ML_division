from graph import *
from run import Runner,fun,cout,check,ImageOps,Image,P,I
from ref import lab,rep
get=fun('InterpreterGetTensor',P,P,I)
def at(runner,id):
 a=np.empty(orig[id],dtype='f4')
 check(cout(get(runner.ctx,id),a.ctypes.data,a.nbytes));return a
def feat(runner,im):
 plain=runner(im)
 features=[at(runner,i).reshape(-1,80) for i in [461,497,550]]
 dec=at(runner,601)[0].T;scale=at(runner,239);offset=at(runner,245)
 xy=(dec[:,:2]-offset)/scale;wh=dec[:,2:4]/scale
 boxes=np.clip(np.column_stack([xy-wh/2,xy+wh/2]),0,1)
 return features,dec[:,4:],boxes,plain
def ious(boxes,box):
 box=np.asarray(box)
 a=np.maximum(0,np.minimum(boxes[:,2:],box[2:])-np.maximum(boxes[:,:2],box[:2])).prod(1)
 return a/(np.prod(boxes[:,2:]-boxes[:,:2],axis=1)+np.prod(box[2:]-box[:2])-a+1e-9)
def load_img(f):return np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB"))
if __name__=='__main__':
 tapped("work/feature.tflite")
 r=Runner("work/feature.tflite");ws=read_weights()
 for i in rep:
  X,Y,B,plain=feat(r,load_img('photos/%02d.jpg'%i))
  order=Y.argmax(0)
  P0=expit(np.concatenate([net(x,w) for x,w in zip(X,ws)]))
  assert np.max(abs(P0-Y))<1e-4 and np.max(abs(B[order]-plain['boxes']))<1e-5
  ov=ious(B,lab[i][1:]);obj=Y.max(1)
  print(i,[(round(float(z.max()),3),round(float(v.max()),3)) for z,v in zip(np.split(ov,[3136,3920]),np.split(obj,[3136,3920]))])
