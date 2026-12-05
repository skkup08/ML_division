from graph import *
from run import Runner,fun,cout,check,ImageOps,Image,P,I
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
