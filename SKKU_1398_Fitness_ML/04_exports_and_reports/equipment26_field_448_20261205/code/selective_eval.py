"""Report label/position, regressions and matched coverage, with actual TFLite checks."""
from selective_fit import splits
from assess import *
from adapter import expand,read,START
from paired_scores import compare
import sys

def pair(name):
    d=read(name)
    return d['s'],d['b']

def verify_outputs(expected,observed):
    s,b=observed
    k=s.argmax(1)
    assert (k==expected[0].argmax(1)).all()
    err=float(np.max(np.abs(s-expected[0])))
    box_err=float(np.max(np.abs(b[np.arange(len(b)),k]-expected[1][np.arange(len(b)),k])))
    assert err<1e-4 and box_err<1e-5
    return dict(n=len(k),score_max_error=err,winning_box_max_error=box_err)

def field_scores(methods):
    truth=list(map(label,field))
    base=read('field')
    results={}
    for mode in ('views','station'):
        models=dict(app640=pair('app640_field'),base448=(base['base'],base['basebox']),
                    old448=pair('adapter'+mode))
        for m in methods:
            models[m]=pair(m+'_'+mode)
        ix=[i for i,q in enumerate(field) if int(q['view_representative'])]
        all_scores=compare(models,truth)
        for key,d in models.items():
            all_scores[key]['representative_joint']=metrics(d[0][ix],d[1][ix],[truth[i] for i in ix])['joint']
        results[mode]=all_scores
    return results

def development(methods):
    F=field_scores(methods)
    truth=list(map(gold,sources()[1]))
    v=read('val')
    models=dict(app640=pair('app640_val'),base448=(v['base'],v['basebox']),old448=pair('old448_val'))
    for key in methods:
        models[key]=cached(list(read(key+'_all0').values()),v)
    F['internal_val']=compare(models,truth)
    for mode,d in F.items():
        for key,r in d.items():
            print(mode,key,r['joint'],r['threshold_025']['wrong'],
                  r['same_coverage']['base448_count']['wrong'],r['paired'].get('base448'))
    dump('result/development.json',F)

def lock(name):
    p=Path('work',name+'.tflite')
    weights=list(read(name+'_all0').values())
    kept=[weights[0][:,:80],weights[1][:80],weights[2][:80],weights[3]]
    assert all(np.array_equal(a,b) for a,b in zip(kept,START[2]))
    # Refitting the released recipe is a control for input and method parity.
    assert Path('old.tflite').read_bytes()==Path('work/adapter.tflite').read_bytes()
    out=Path('result/equipment26_v4_selective_448.tflite')
    if out.exists():
        raise FileExistsError(out)
    out.write_bytes(p.read_bytes())
    dump('result/lock.json',dict(method=name,path=str(out),
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size,
        base_weights_unchanged=True,refit_matches_released_v4=True))

def locked():
    d=json.loads(Path('result/lock.json').read_text())
    assert hashlib.sha256(Path(d['path']).read_bytes()).hexdigest()==d['sha256']
    return d

def verify():
    info=locked()
    name=info['method']
    res={}
    for mode in ('station','views'):
        expected=pair(name+'_'+mode)
        pred=[np.empty_like(a) for a in expected]
        for k,group,ix in splits(mode):
            path=f'work/verify_{mode}_{k}.tflite'
            expand(path,list(read(name+'_'+mode+str(k)).values()))
            pred[0][ix],pred[1][ix]=direct(Runner(path),(load_img('photos/'+field[i]['photo_id']+'.jpg') for i in ix))
        res[mode]=verify_outputs(expected,pred)
        assert byfield(*expected)==byfield(*pred)
    _,val,_,load=sources()
    r=Runner(info['path'])
    expected=cached(list(read(name+'_all0').values()),read('val'))
    pred=direct(r,(load(q) for q in val))
    res['val']=verify_outputs(expected,pred)
    truth=list(map(gold,val))
    assert metrics(*expected,truth)==metrics(*pred,truth)
    for h,w in [(277,419),(351,233),(448,448)]:
        r(np.zeros((h,w,3),'u1'))
    dump('result/verification.json',res)

def test(name):
    info=locked()
    files=dict(app640='base.tflite',base448='448.tflite',old448='old.tflite',new448=info['path'])
    _,_,test,load=sources()
    assert len(test)==205 and sum(len(gold(q)) for q in test)==207
    if name=='report':
        models={k:pair(k+'_test') for k in files}
        dump('result/test.json',compare(models,list(map(gold,test))))
    else:
        s,b=direct(Runner(files[name]),(load(q) for q in test))
        np.savez('work/'+name+'_test.npz',s=s,b=b)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='dev': development(sys.argv[2:])
    elif mode=='lock': lock(sys.argv[2])
    elif mode=='verify': verify()
    elif mode=='test': test(sys.argv[2])
    else: raise ValueError(mode)
