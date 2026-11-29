"""Package an explicit allowlist of model, evaluation and example files."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import zipfile

root, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
models = ['equipment26_min200.pt','equipment26_anysize.tflite']
meta = {}
for name in models:
    f = root/'model'/name
    meta[name] = dict(bytes=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    shutil.copyfile(f, out/name)
(root/'model/checksums.json').write_text(json.dumps(meta,indent=2)+'\n')
shutil.copyfile(root/'model/checksums.json', out/'checksums.json')
files = ['README.md','model/class_mapping.json','model/checksums.json','code/predict.py','code/evaluate.py',
         'metrics/test.json','metrics/per_class_26.csv','metrics/training_history.csv','metrics/conversion.json']
with zipfile.ZipFile(out/'equipment26_min200_rebuild.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for name in files+['model/'+n for n in models]:
        z.write(root/name,name)
print(meta)
