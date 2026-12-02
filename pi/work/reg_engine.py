"""Warm single-request inference using the original fitted arrays and arithmetic."""
import sys
import struct
from pathlib import Path
import numpy as np

class Regression:
    def __init__(self,root,ds):
        with np.load(root/(ds+'_weights.npz'),allow_pickle=False) as f:
            self.w={k:f[k] for k in f.files}
        self.nominal=2. if ds=='XJTU' else 3.
        self.kernel=ds=='XJTU'
        if self.kernel:
            self.centers=self.w['centers'].astype(np.float64)
            self.norm2=np.einsum('ij,ij->i',self.centers,self.centers)
        self.size=(len(self.w['med'])+1)*8

    def infer(self,raw):
        values=np.frombuffer(raw,dtype='<f8')
        w=self.w
        x=values[:-1]
        missing=~np.isfinite(x)
        x=(np.where(missing,w['med'],x)-w['med'])/w['scale']
        if self.kernel:
            row=np.concatenate([np.clip(x,-6,6),missing]).astype(np.float32).astype(np.float64)
            dist=np.maximum(self.norm2-2*(self.centers@row)+row@row,0).astype(w['centers'].dtype)
            k=np.exp(-w['gamma']*dist).astype(w['norm'].dtype)
            h=float((k@w['norm'].T)@w['coef']+w['bias'])/100
        else:
            h=float(np.clip(x,-12,12)@w['coef']+w['bias'])
        s=float(np.clip(1-values[-1]/(self.nominal*np.clip(h,.1,1.4)),0,1))
        return s,h

if __name__=='__main__':
    model=Regression(Path(__file__).resolve().parent,sys.argv[1])
    while True:
        raw=sys.stdin.buffer.read(model.size)
        if not raw:break
        if len(raw)!=model.size:raise EOFError('incomplete regression request')
        sys.stdout.buffer.write(struct.pack('<dd',*model.infer(raw)))
        sys.stdout.buffer.flush()
