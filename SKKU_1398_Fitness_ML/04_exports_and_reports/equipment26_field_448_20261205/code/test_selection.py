import unittest
import numpy as np
from selection import select,rerank_region
middle=[.25,.1,.75,.9];edge=[.01,.11,.20,.89]
def raw(*items):
    s=[0.]*26;b=[[0]*4 for _ in s]
    for i,v,box in items:s[i]=v;b[i]=box
    return {"scores":s,"boxes":b}
def decide(*items,focus=None):
    r=raw(*items)
    return select(r['scores'],r['boxes'],focus)
class Cases(unittest.TestCase):
    def test_single(self):
        r=decide((0,.8,middle))
        self.assertEqual(r['state'],'SUGGEST')
        self.assertFalse(r['auto_commit'])
        self.assertTrue(r['can_reselect'])
    def test_two(self):
        r=decide((14,.5,middle),(6,.97,edge))
        self.assertEqual(r['state'],'CHOOSE_REGION')
        self.assertEqual(r['groups'][0][0]['yolo_id'],14)
    def test_name_collision(self):
        r=decide((4,.65,middle),(7,.6,middle))
        self.assertEqual(r['state'],'CHOOSE_NAME')
        self.assertEqual(len(r['groups'][0]),2)
    def test_nested(self):
        self.assertEqual(decide((4,.8,middle),(7,.4,[.4,.4,.6,.6]))['state'],'CHOOSE_NAME')
    def test_low(self):
        self.assertEqual(decide((4,.24,middle))['state'],'RETRY')
    def test_threshold(self):
        self.assertEqual(decide((4,.25,middle))['state'],'CHECK')
    def test_weak_competitor(self):
        r=decide((4,.26,middle),(7,.24,middle))
        self.assertTrue(r['groups'][0][1]['below_threshold'])
    def test_peripheral(self):
        self.assertEqual(decide((6,.91,edge))['state'],'CHECK')
    def test_bad_output(self):
        for r in [decide((4,float('nan'),middle)),decide((7,.5,[1,1,0,0])),select([0.]*25,[])]:
            self.assertEqual(r['state'],'MODEL_ERROR')
    def test_tap_miss(self):
        self.assertEqual(decide((7,.95,edge),focus=[.6,.4])['state'],'RETRY')
    def test_same_class_two_calls(self):
        im=np.zeros((200,300,3),np.uint8)
        fn=lambda im:raw((0,.85,[.2,.2,.8,.8]))
        for region,expected in [([0,0,.5,1],[.1,.2,.4,.8]),([.5,0,1,1],[.6,.2,.9,.8])]:
            r=rerank_region(im,fn,region)
            self.assertEqual(r['groups'][0][0]['yolo_id'],0)
            np.testing.assert_allclose(r['groups'][0][0]['box'],expected)
    def test_crop_error(self):
        im=np.zeros((200,300,3),np.uint8)
        def fail(_):raise RuntimeError('test')
        for box in [[0,0,.01,1],[0,0,-1,1]]:
            self.assertEqual(rerank_region(im,fail,box)['state'],'BAD_REGION')
        self.assertEqual(rerank_region(im,fail,middle)['state'],'MODEL_ERROR')
    def test_invalid_tap(self):
        self.assertEqual(decide((4,.8,middle),focus=[-1,.1])['state'],'BAD_REGION')
if __name__=='__main__':unittest.main()
