"""Run in the private working directory after initializing the legacy pipeline."""
import unittest
import numpy as np
from selective_data import supervision
from paired_scores import at_count,compare,outcomes
from selective_fit import splits

B=np.array([.1,.1,.8,.8])
OUTSIDE=np.array([.82,.82,1,1])
def mock(winner):
    s=np.full(26,.001);s[winner]=.8
    return dict(scores=s,boxes=np.tile(B,(26,1)))

def get(pred,truth):
    return supervision(pred,truth,np.tile(pred['scores'],(2,1)),np.array([B,OUTSIDE]),[0,1])

class SelectiveTests(unittest.TestCase):
    def test_keep_correct(self):
        state,delta=get(mock(20),[(20,B)])
        self.assertEqual(state,'preserve')
        self.assertFalse(delta.any())

    def test_only_matching_anchor(self):
        state,delta=get(mock(17),[(20,B)])
        self.assertEqual(state,'correct')
        self.assertGreater(delta[0],0.)
        self.assertEqual(delta[1],0.)

    def test_unmatched_and_ambiguous(self):
        for truth in ([(20,OUTSIDE)],[(20,B),(24,B)]):
            state,delta=get(mock(17),truth)
            self.assertEqual(state,'unmatched')
            self.assertFalse(delta.any())

    def test_name_is_not_joint(self):
        a=mock(20)
        _,names,joint=outcomes(([a['scores']],[a['boxes']]),[[(20,OUTSIDE)]])
        self.assertTrue(names[0])
        self.assertFalse(joint[0])

    def test_match_count_ties(self):
        hit=np.array([True,False])
        self.assertEqual(at_count(np.ones(2),hit,hit,1)['wrong'],.5)
        self.assertEqual(at_count(np.ones(2),hit,hit,0)['shown'],0)

    def test_paired_changes(self):
        def bundle(ks):
            return (np.array([mock(k)['scores'] for k in ks]),
                    np.array([mock(k)['boxes'] for k in ks]))
        models=dict(app640=bundle([20,17]),base448=bundle([17,20]))
        v=compare(models,[[(20,B)]]*2)
        self.assertEqual(v['base448']['paired']['app640'],dict(fixed=1,lost=1))

    def test_all_field_ids_once(self):
        for mode in ('station','views'):
            self.assertEqual(sorted(i for _,_,ix in splits(mode) for i in ix), list(range(20)))

if __name__=='__main__':
    unittest.main()
