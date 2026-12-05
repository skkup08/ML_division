"""Materialize SHA-verified original photos only; never use archive names as paths."""
from pathlib import Path
import zipfile, hashlib, csv, re
def recover(archives,manifest,dest):
    rows = list(csv.DictReader(Path(manifest).open(encoding='utf-8-sig')))
    keys = {q['sha256']:q['photo_id'] for q in rows}
    assert len(keys)==len(set(keys.values()))==len(rows)==63
    assert all(re.fullmatch('[AB][0-9]{2}',i) for i in keys.values())
    dest.mkdir(exist_ok=False)
    for path in archives:
        matched = unknown = 0
        with zipfile.ZipFile(path) as z:
            for f in z.infolist():
                if f.is_dir() or '__MACOSX' in f.filename or Path(f.filename).name.startswith('.'):
                    continue
                assert f.file_size<=40_000_000
                raw=z.read(f)
                key=hashlib.sha256(raw).hexdigest()
                if key in keys:
                    (dest/(keys[key]+'.jpg')).write_bytes(raw)
                    matched+=1
                else:
                    unknown+=1
        print('verified',matched,'unmatched',unknown)
    assert len(list(dest.glob('*.jpg')))==63
if __name__=='__main__':
    recover(Path('upload').glob('*.zip'),'labels.csv',Path('photos'))
