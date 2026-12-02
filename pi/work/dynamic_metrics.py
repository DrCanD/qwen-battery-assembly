"""Time-interval scorer from the physical-board runner."""
import numpy as np

def metric(t,e,start,end):
    lo=np.maximum(start,t[:-1])
    hi=np.minimum(end,t[1:])
    keep=(hi>lo)&np.isfinite(e[1:])&np.isfinite(e[:-1])
    if not keep.any():
        return dict(coverage=0.,mae=None,rmse=None,bias=None)
    tt=t[:-1][keep]
    slope=np.diff(e)[keep]/np.diff(t)[keep]
    a=e[:-1][keep]+slope*(lo[keep]-tt)
    b=e[:-1][keep]+slope*(hi[keep]-tt)
    dt=hi[keep]-lo[keep]
    avg=lambda v: float(np.average(v,weights=dt))
    return dict(coverage=float(dt.sum()/(end-start)),mae=avg((np.abs(a)+np.abs(b))*.5),
                rmse=float(np.sqrt(avg((a*a+b*b)*.5))),bias=avg((a+b)*.5))
