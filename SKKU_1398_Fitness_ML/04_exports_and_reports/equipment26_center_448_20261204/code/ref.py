"""Load locally provided targets without embedding field annotations in code."""
import csv
from pathlib import Path


def load_targets(path):
    labels, primary = {}, []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            filename = row['사진']
            i = int(Path(filename).stem)
            if i < 1 or filename != f'{i:02}.jpg' or i in labels:
                raise ValueError('Expected a unique, zero-padded image filename')
            role = row['용도']
            if role == '분류 보류':
                labels[i] = (None, 0., 0., 0., 0.)
                continue
            if role not in ('대표', '추가 구도'):
                raise ValueError('Invalid role')
            c = int(row['yolo_id'])
            left, top, right, bottom = map(float, (
                row['왼쪽'], row['위'], row['오른쪽'], row['아래']
            ))
            if not (0 <= c < 26 and 0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError('Invalid class or normalized bounding box')
            labels[i] = (c, left, top, right, bottom)
            if role == '대표':
                primary.append(i)
    if len(primary) < 4 or len(primary) != len({labels[i][0] for i in primary}):
        raise ValueError('Use one primary image per class and at least four classes')
    return dict(sorted(labels.items())), sorted(primary)


lab, rep = load_targets('targets.csv')
