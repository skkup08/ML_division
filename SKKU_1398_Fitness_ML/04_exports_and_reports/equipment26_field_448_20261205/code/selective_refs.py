"""Cache v3 and the already released v4 for paired evaluation, never for fitting."""
from assess import *
assert hashlib.sha256(Path('old.tflite').read_bytes()).hexdigest()=='d729384f50a8eca1e8060c556e0bc60b200cb8316a55b1d219ad5a04d0bee157'
if __name__=='__main__':
    _,val,_,load=sources()
    for key,path in [('app640','base.tflite'),('old448','old.tflite')]:
        r=Runner(path)
        # Released v4 trained on these field originals. Do not score it as held out.
        if key=='app640':
            s,b=direct(r,(load_img('photos/'+q['photo_id']+'.jpg') for q in field))
            np.savez('work/'+key+'_field.npz',s=s,b=b)
        s,b=direct(r,(load(q) for q in val))
        np.savez('work/'+key+'_val.npz',s=s,b=b)
