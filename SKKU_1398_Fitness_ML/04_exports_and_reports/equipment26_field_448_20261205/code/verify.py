"""Run the actual exported files, including the frozen internal test split."""
from learn import *
def verify():
 model='result/equipment26_field_448.tflite'
 raw=bytearray(Path(model).read_bytes())
 from adapter import expand
 w=list(read('chosen').values())
 base=START[2]
 for x,y in zip([w[0][:,:80],w[1][:80],w[2][:80],w[3]],base):assert np.array_equal(x,y)
 assert len(raw)>len(b)
 for i,axis in [(105,0),(11,0),(104,3),(551,3),(552,3),(553,3)]:
  k=target(t[i],0)+4+4*axis
  assert st.unpack_from('<i',raw,k)[0]==len(w[1]);raw[k:k+4]=b[k:k+4]
 for arr,i in zip(w[:3],PARAMS[2][:3]):
  k=loc(buf[n(loc(t[i],2))],0);off=k+st.unpack_from('<I',raw,k)[0]
  assert off>=len(b) and raw[off+4:off+4+arr.nbytes]==arr.T.tobytes()
  raw[k:k+4]=b[k:k+4]
 assert raw[:len(b)]==b
 summary={'added_channels':len(w[1])-80,'original_weights_retained':True,'only_stride32_class_layers_expanded':True}
 summary['hashes']={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest()for p in ['base.tflite','448.tflite','prev.tflite',model]}
 replay,val,test,load=sources()
 r=Runner(model)
 w=list(read('chosen').values())
 D=read('val')
 sn,bn=cached(w,D)
 s,z=direct(r,(load(q)for q in val))
 idx=s.argmax(1)
 error=float(np.max(np.abs(sn-s)))
 assert error<1e-4 and (idx==sn.argmax(1)).all()
 assert np.max(np.abs(z[np.arange(len(s)),idx]-bn[np.arange(len(s)),idx]))<1e-5
 truth=list(map(gold,val))
 assert metrics(sn,bn,truth)==metrics(s,z,truth)
 summary['val_max_score_error']=error
 summary['val_base448']=metrics(D['base'],D['basebox'],truth)
 summary['val_updated448']=metrics(s,z,truth)
 summary['fit44_NOT_holdout']=metrics(*direct(r,(load_img('photos/'+q['photo_id']+'.jpg')for q in core)),list(map(label,core)))
 for sz in [(167,316,3),(302,185,3),(448,448,3)]:r(np.zeros(sz,'u1'))
 dump('result/verification.json',summary)
 print(summary,flush=True)
def locked_test():
 _,_,test,load=sources()
 truth=list(map(gold,test))
 assert len(truth)==205 and sum(map(len,truth))==207
 result={}
 for name,path in [('updated448','result/equipment26_field_448.tflite'),('base448','448.tflite'),('app640','base.tflite')]:
  res=metrics(*direct(Runner(path),(load(r)for r in test)),truth)
  print(name,res,flush=True);result[name]=res
 dump('result/internal_test.json',result)
if __name__=='__main__':
 if sys.argv[1]=='val':verify()
 elif sys.argv[1]=='test':locked_test()
