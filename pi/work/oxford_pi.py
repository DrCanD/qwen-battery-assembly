import csv
import json
import struct
import sys
import time
import os
from pathlib import Path
import numpy as np
from reg_engine import Regression

ROOT=Path(__file__).resolve().parent
BASE=Path.home()/'qwen_pi5_batarya'
ZIP=Path(os.environ['BATTERY_PI_APP'])
sys.path.insert(0,str(ZIP))
import device
import measure

def main():
    device.require_pi()
    start=time.monotonic()
    base=Path(os.environ['BATTERY_PI_RUNTIME'])
    with (ROOT/'identifiers.csv').open(newline='') as f:records=list(csv.DictReader(f))
    reg=Regression(ROOT,'KIT')
    q=(ROOT/'qwen.f32').read_bytes()
    x=(ROOT/'reg.f64').read_bytes()
    assert len(q)==len(records)*860 and len(x)==len(records)*reg.size
    with measure.Engine(base,Path(os.environ['BATTERY_PI_MODEL']),'KIT','pool',[0],ROOT/'engine.stderr') as engine:
        with (ROOT/'04_pi_kapasite.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['record','cell','split','qwen_ratio','regression_ratio'])
            for j,r in enumerate(records):
                _,a=engine.infer(measure.block(q,j))
                _,b=reg.infer(x[j*reg.size:(j+1)*reg.size])
                w.writerow([r['record'],r['cell'],r['split'],a,b])
                if (j+1)%50==0:
                    f.flush()
                    print('Oxford',j+1,len(records),round(time.monotonic()-start,1),flush=True)
    device.save(ROOT/'04_pi_kosu.json',dict(board=device.identity(),complete=True,n=len(records),elapsed_s=time.monotonic()-start,
            qwen_wire_sha256=device.sha_file(ROOT/'qwen.f32'),regression_wire_sha256=device.sha_file(ROOT/'reg.f64'),
            qwen_head_sha256=device.sha_file(base/'KIT.head'),regression_weights_sha256=device.sha_file(ROOT/'KIT_weights.npz')))

if __name__=='__main__':
    main()
