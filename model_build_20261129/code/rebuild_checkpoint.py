"""Build an Ultralytics inference checkpoint from the public base and verified numerical head parameters."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import re
import numpy as np
import torch

BASE_SHA256 = '7af2ceb79edad610f40369bdac110f2aeb80fae40c2921ec95a70eb081bc585b'

def state_digest(state):
    digest = sha256()
    for name in sorted(state):
        values = state[name].detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(values.dtype), list(values.shape)], separators=(',', ':')).encode() + b'\0')
        digest.update(values.tobytes())
    return digest.hexdigest()

def build(base, folder, output):
    if sha256(base.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError('Unexpected base detector')
    # This is the previously published and hash-pinned Ultralytics project checkpoint.
    original = torch.load(base, map_location='cpu', weights_only=False)
    network = original['model'].half().eval()
    params = network.state_dict()
    meta = json.loads((folder / 'index.json').read_text())
    if len(meta['layers']) > len(params):
        raise ValueError('Unexpected number of updated layers')
    seen = set()
    for item in meta['layers']:
        name = item['name']
        if name in seen or name not in params or not name.startswith('model.23.'):
            raise ValueError('Unknown or repeated detector head parameter: ' + name)
        seen.add(name)
        tensor = params[name]
        dtype = tensor.detach().numpy().dtype
        if item['shape'] != list(tensor.shape) or item['dtype'] != str(dtype):
            raise ValueError('Mismatched parameter specification: ' + name)
        values = []
        for part in item['parts']:
            if not re.fullmatch(r'layer_[0-9]{3}_[0-9]{3}\.json', part):
                raise ValueError('Invalid parameter file')
            vals = json.loads((folder / part).read_text())
            if not isinstance(vals, list) or not all(type(v) in (float, int) for v in vals):
                raise ValueError('Only a list of numeric weights is accepted')
            values.extend(vals)
        array = np.asarray(values, dtype=dtype)
        if array.size != tensor.numel() or not np.all(np.isfinite(array)):
            raise ValueError('Invalid weights: ' + name)
        tensor.copy_(torch.from_numpy(array.reshape(tensor.shape)))
    if state_digest(params) != meta['state_sha256']:
        raise ValueError('Weights differ from the trained model')
    network.load_state_dict(params)
    train_args = dict(task='detect', imgsz=416, data='data.yaml', epochs=8, batch=12, freeze=23, seed=1398)
    network.args = train_args
    checkpoint = dict(model=network, train_args=train_args, epoch=-1, optimizer=None, version='8.4.194',
                      license=original.get('license'), docs=original.get('docs'))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    print('Verified detector state', meta['state_sha256'])

if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path);p.add_argument('folder', type=Path);p.add_argument('output', type=Path)
    a=p.parse_args();build(a.base,a.folder,a.output)
