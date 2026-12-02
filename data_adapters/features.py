"""Fixed causal V/I/T features; no capacity, age or full-cycle duration input."""
from __future__ import annotations
import numpy as np

GRID_POINTS = 24
SOH_START_S = 60.0
SOH_END_S = 300.0
SOC_HISTORY_S = 128.0

class IneligibleWindow(ValueError):
    pass

def contract():
    names=[]; floors=[]
    for channel,floor in [('voltage_v',0.005),('current_a',0.01),('temperature_c',0.5)]:
        names += [f'{channel}_sample_{i:02d}' for i in range(GRID_POINTS)]
        floors += [floor]*GRID_POINTS
    names += ['temperature_available','voltage_change_v','voltage_std_v',
              'current_mean_a','current_std_a','temperature_change_c']
    floors += [1.0,0.005,0.005,0.01,0.01,0.5]
    return {'feature_names':names,'scale_floor':floors,
            'sampling':'previous observed sample only; never future interpolation',
            'soc_history_s':SOC_HISTORY_S,'soh_observation_s':[SOH_START_S,SOH_END_S],
            'temperature_missing':'zero filled with explicit availability mask',
            'excluded_inputs':['capacity','cycle_id','age','full_cycle_duration',
                               'future_reference','initial_soc','full_curve_normalization']}

def _channels(record):
    t=np.asarray(record['t_s'],float).reshape(-1)
    v=np.asarray(record['voltage_v'],float).reshape(-1)
    i=np.asarray(record['current_a'],float).reshape(-1)
    temp=np.asarray(record.get('temperature_c',np.full(t.shape,np.nan)),float).reshape(-1)
    if len(temp)==1 and len(t)>1: temp=np.full(t.shape,temp[0])
    if not len(t) or not (len(t)==len(v)==len(i)==len(temp)):
        raise IneligibleWindow('inconsistent channel lengths')
    if not np.all(np.isfinite(t)) or np.any(np.diff(t)<=0):
        raise IneligibleWindow('time must be finite and strictly increasing')
    return t,v,i,temp

def extract(record, start_s, end_s):
    t,v,i,temp=_channels(record)
    if not end_s>start_s or t[0]>start_s or t[-1]<end_s:
        raise IneligibleWindow('observation interval not covered')
    prior=t<=end_s
    dt=np.diff(t[prior]); dt=dt[dt>0]
    if not len(dt): raise IneligibleWindow('too few observations')
    typical=float(np.median(dt))
    max_hold=min(120.0,max(10.0,3.0*typical))
    grid=np.linspace(start_s,end_s,GRID_POINTS)
    index=np.searchsorted(t,grid,side='right')-1
    if np.any(index<0) or np.max(grid-t[index])>max_hold:
        raise IneligibleWindow('missing measurements or excessive gap')
    vv=v[index]; ii=i[index]; tt=temp[index]
    if not np.isfinite(vv).all() or not np.isfinite(ii).all():
        raise IneligibleWindow('nonfinite voltage or current')
    # Raw measured amperes are independent of nameplate or measured capacity.
    # Fold-local scaling handles units; no capacity enters the input path.
    available=bool(np.isfinite(tt).all())
    if not available: tt=np.zeros_like(tt)
    values=np.concatenate([vv,ii,tt,[float(available),vv[-1]-vv[0],np.std(vv),
                                        np.mean(ii),np.std(ii),tt[-1]-tt[0]]]).astype(np.float32)
    assert len(values)==len(contract()['feature_names']) and np.isfinite(values).all()
    audit={'window_start_s':float(start_s),'window_end_s':float(end_s),
           'last_input_time_s':float(t[index[-1]]),'distinct_samples':len(set(index.tolist())),
           'median_dt_s':typical,'temperature_available':available}
    return values,audit

def soh_features(record):
    origin=float(record.get('metadata',{}).get('feature_origin_s',np.asarray(record['t_s'])[0]))
    return extract(record,origin+SOH_START_S,origin+SOH_END_S)

def soc_windows(record, stride_s=30.0, max_windows=128, selection_phase=0.5):
    """Reference values are labels only; NaNs or unqualified references are skipped."""
    ref=record.get('metadata',{}).get('soc_reference') or {}
    if not ref.get('usable',False) or not ref.get('primary_ranking_eligible',False):
        return
    labels=np.asarray(ref.get('values',[]),float).reshape(-1)
    t=np.asarray(record['t_s'],float).reshape(-1)
    if len(labels)!=len(t): raise IneligibleWindow('SoC label alignment mismatch')
    candidates=[]; next_end=t[0]+SOC_HISTORY_S
    for j in range(len(t)):
        if t[j]<next_end or not np.isfinite(labels[j]) or not 0<=labels[j]<=1: continue
        candidates.append(j); next_end=t[j]+stride_s
    if max_windows<1 or not 0<=selection_phase<1:
        raise ValueError('positive quota and phase in [0,1) required')
    if len(candidates)>max_windows:
        if max_windows==1:
            candidates=[candidates[min(len(candidates)-1,int(selection_phase*len(candidates)))]]
        else:
            candidates=np.asarray(candidates)[np.unique(np.linspace(0,len(candidates)-1,max_windows,dtype=int))].tolist()
    for j in candidates:
        try: x,audit=extract(record,t[j]-SOC_HISTORY_S,t[j])
        except IneligibleWindow: continue
        yield x,float(labels[j]),audit
