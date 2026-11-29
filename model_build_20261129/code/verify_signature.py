"""Check the published TFLite signature on two differently shaped RGB inputs."""
from pathlib import Path
import sys
import numpy as np
from ai_edge_litert.interpreter import Interpreter

engine = Interpreter(model_path=str(Path(sys.argv[1])),num_threads=1)
assert engine.get_input_details()[0]['shape_signature'].tolist()==[1,-1,-1,3]
spec=engine.get_signature_list()['rank']
assert spec['inputs']==['image'] and set(spec['outputs'])=={'class_scores','best_boxes'}
rank=engine.get_signature_runner('rank')
for h,w in [(151,329),(289,145)]:
    out=rank(image=np.full((1,h,w,3),114,np.uint8))
    assert out['class_scores'].shape==(26,) and out['best_boxes'].shape==(26,4)
    assert all(np.isfinite(v).all() for v in out.values())
print('rank signature and dynamic RGB shapes verified')
