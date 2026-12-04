"""Audit supervised class coverage and errors in the station-held-out fits."""
from collections import Counter
from selective_fit import splits
from selective_eval import locked, read, pair, field, label, dump, np
from data import active, ious

def audit():
    name = locked()['method']
    scores, boxes = pair(name + '_station')
    base = read('field')['base']
    result = {}
    for fold, groups, ix in splits('station'):
        ids = [i for vs in groups.values() for rows in vs.values() for i in rows]
        classes = {label(field[i])[0][0] for i in ix}
        assert len(classes) == 1
        c = next(iter(classes))
        support = sum(label(active[i])[0][0] == c for i in ids)
        extra_weights = read(f'{name}_station{fold}')['arr_2'][80:, c]
        confusions, counts = Counter(), Counter()
        for i in ix:
            k = int(scores[i].argmax())
            gt = label(field[i])[0][1]
            aligned = ious(boxes[i, k:k+1], gt)[0] >= .5
            counts['joint'] += int(aligned and k == c)
            counts['wrong_name_aligned'] += int(aligned and k != c)
            counts['wrong_name_shown'] += int(k != c and scores[i,k] >= .25)
            if k != c:
                confusions[str(k)] += 1
        delta = float(np.abs(scores[ix, c] - base[ix, c]).max())
        result[str(c)] = dict(n=len(ix), center_train_same_class=support,
                              added_nonzero_weights=int(np.count_nonzero(extra_weights)),
                              max_absolute_score_delta=delta, wrong_top1=dict(confusions),
                              **counts)
    return result

if __name__ == '__main__':
    dump('result/heldout_classes.json', audit())
