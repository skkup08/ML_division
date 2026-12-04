"""Lock the validation-selected adapter before running verify.py test."""
from adapter import *
if __name__=='__main__':
 report=json.loads(Path('result/adapter.json').read_text())
 winner=report['final']['winner']
 assert protect.guard(winner['val'])[0]
 w=list(read('adapter').values())
 expand('result/equipment26_field_448.tflite',w)
 np.savez('work/chosen.npz',*w)
 dump('result/locked.json',winner)
 print('LOCKED',winner)
