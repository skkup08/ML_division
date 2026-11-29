"""Produce deterministic RGB inputs for the converter's float32 graph checks."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image

out = Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
y,x=np.mgrid[:128,:128]
for i in range(20):
    rgb=np.stack(((x*2+i*11)%256,(y*2+i*7)%256,(x+y+i*13)%256),axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(out/f'{i:02d}.jpg',quality=90)
