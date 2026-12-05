"""Photo to suggested classes using the bundled TFLite and selection policy."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
from selection import select,rerank_region
ROOT=Path(__file__).resolve().parents[1]/'model'

def predict(path,region=None,focus=None,runner=None,selective=False):
    with Image.open(path) as source:
        image=np.asarray(ImageOps.exif_transpose(source).convert('RGB'))
    if runner is None:
        from ai_edge_litert.interpreter import Interpreter
        filename='equipment26_v4_selective_448.tflite' if selective else 'equipment26_field_448.tflite'
        folder=Path(__file__).resolve().parents[4]/'model' if selective else ROOT
        engine=Interpreter(model_path=str(folder/filename),num_threads=2)
        fn=engine.get_signature_runner('rank')
        def runner(a):
            r=fn(image=a[None])
            return dict(scores=r['class_scores'],boxes=r['best_boxes'])
    if region is not None:
        result=rerank_region(image,runner,region,focus)
    else:
        raw=runner(image)
        result=select(raw['scores'],raw['boxes'],focus)
    names={c['yolo_id']:c['name_ko'] for c in json.loads((ROOT/'classes.json').read_text())}
    for group in result['groups']:
        for item in group:
            item['equipment']=names[item['yolo_id']]
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('image')
    cli.add_argument('--region',nargs=4,type=float)
    cli.add_argument('--focus',nargs=2,type=float)
    cli.add_argument('--selective',action='store_true',help='Use the final v4 model')
    args=cli.parse_args()
    print(json.dumps(predict(args.image,args.region,args.focus,selective=args.selective),ensure_ascii=False,indent=2))
