"""Wang2024 measured same-session charge-balance references, never ageing SoH."""
from __future__ import annotations
import hashlib,re
from pathlib import Path
import numpy as np
NOMINAL={1:3.2,2:3.2,3:10.,4:10.,5:3.2,6:10.}
FIELDS=['Test Time (s)','Step Time (s)','Cycle Index','Step Index','Current (A)','Voltage (V)',
        'Charge Capacity (Ah)','Discharge Capacity (Ah)','Aux_Temperature_1 (C)']

def read_frame(path):
    import pandas as pd
    f=pd.read_csv(path,usecols=FIELDS)
    for c in FIELDS:f[c]=pd.to_numeric(f[c],errors='coerce')
    return f

def counter_from_start(values):
    """Unwrap documented nonnegative capacity counter resets, do not smooth."""
    x=np.asarray(values,np.float64)
    if len(x)==0 or not np.isfinite(x).all() or np.any(x < -1e-6):raise ValueError('Invalid measured Ah counter')
    change=np.diff(x);reset=change < -1e-5
    # A decrease is a reset only when the new counter is close to zero.
    if np.any(reset & (x[1:]>1e-3)):raise ValueError('Unexplained capacity-counter decrease')
    increment=np.where(reset,x[1:],np.maximum(change,0.))
    return np.r_[0.,np.cumsum(increment)],int(reset.sum())

def _charge_gate(f,step,nominal):
    x=f[f['Step Index']==step]
    if len(x)<20:return False
    v=x['Voltage (V)'].to_numpy();i=x['Current (A)'].to_numpy()
    return bool(np.isfinite(v).all() and np.isfinite(i).all() and abs(v[-1]-3.9)<=.02 and
                0<=i[-1]<=.02*nominal*1.15 and np.mean(np.abs(i[:min(100,len(i))]-.5*nominal)<=.05*.5*nominal)>.95)

def records_from_frame(f,member,source_sha,audit):
    match=re.fullmatch(r'(Pulse|Driving_cycle)_data_temp(-?\d+)_bat(\d+)\.CSV',Path(member).name)
    if not match:raise ValueError('Unknown Wang filename convention')
    profile,temp,number=match.group(1),int(match.group(2)),int(match.group(3));nominal=NOMINAL[number]
    cell=f'Wang_bat{number}';kind='pulse' if profile=='Pulse' else 'driving'
    if temp not in (-5,5,15,25,35,45):raise ValueError('Unknown source temperature')
    if ('10Ah' in member)!=(nominal==10.):raise ValueError('Filename nominal/physical identity mismatch')
    required=set(FIELDS)
    if not required<=set(f):raise ValueError('Missing verified Arbin fields')
    if not (f['Cycle Index']==1).all():raise ValueError('Unexpected Arbin cycle index; do not infer ageing')
    t=f['Test Time (s)'].to_numpy(np.float64)
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Nonincreasing/invalid Wang chronology')
    refstep=5 if kind=='pulse' else 4;ref=f[f['Step Index']==refstep]
    qref=None;reason=[]
    if len(ref)<20:reason.append('missing_capacity_calibration')
    else:
        idx=ref.index.to_numpy();rv=ref['Voltage (V)'].to_numpy(float);ri=-ref['Current (A)'].to_numpy(float)
        qr=ref['Discharge Capacity (Ah)'].to_numpy(float);previous=float(f['Discharge Capacity (Ah)'].iloc[max(0,int(idx[0])-1)])
        qref=float(qr[-1]-previous);rt=ref['Step Time (s)'].to_numpy(float)
        integral=float(np.trapezoid(ri,rt)+ri[0]*rt[0])/3600
        if not _charge_gate(f,2,nominal):reason.append('initial_charge_not_verified')
        if not (np.isfinite(rv).all() and np.isfinite(ri).all() and rv[-1]<=1.52):reason.append('incomplete_capacity_discharge')
        if not np.mean(np.abs(ri-.2*nominal)<=.05*.2*nominal)>=.98:reason.append('not_0p2C_calibration')
        if not (0<qref<1.5*nominal and abs(qref-integral)<=.02*nominal):reason.append('counter_integral_disagreement')
        if np.any(np.diff(qr)<-1e-6):reason.append('capacity_counter_reset_within_calibration')
        if np.max(np.diff(rt))>max(5.,5*np.median(np.diff(rt))):reason.append('calibration_sampling_gap')
    audit['calibration']={'complete':not reason,'reason':reason,'capacity_ah':qref,'step':refstep}
    if reason:return
    # Reference calibration remains a separate controlled task, not ageing.
    intervals=[('calibration_0p2C',ref.index[0],ref.index[-1]+1,2,True)]
    if kind=='pulse':
        eligible=f.index[(f['Step Index']>=12)&(f['Step Index']<=74)].to_numpy()
        if len(eligible):intervals.append(('enhanced_pulse',int(eligible[0]),int(eligible[-1])+1,10,False))
    else:
        for name,lo,hi,charge in [('driving_A_steps9_15',8,15,6),('driving_B_steps20_26',19,26,17),('driving_C_steps31_37',30,37,28)]:
            eligible=f.index[(f['Step Index']>=lo)&(f['Step Index']<=hi)].to_numpy()
            if len(eligible):intervals.append((name,int(eligible[0]),int(eligible[-1])+1,charge,False))
    for profile,a,b,charge,calibration in intervals:
        s=f.iloc[a:b];out={'profile':profile,'rows':len(s),'status':'CANDIDATE'};audit.setdefault('intervals',[]).append(out)
        if not _charge_gate(f,charge,nominal):out.update(status='EXCLUDED',reason='preceding_full_charge_gate');continue
        if not calibration:
            charge_last=int(f.index[f['Step Index']==charge][-1]);between=f.iloc[charge_last+1:a]
            if len(between) and np.max(np.abs(between['Current (A)']))>.01*nominal:
                out.update(status='EXCLUDED',reason='intervening_non_rest_load');continue
        qd,rd=counter_from_start(s['Discharge Capacity (Ah)']);qc,rc=counter_from_start(s['Charge Capacity (Ah)'])
        if calibration:
            base=float(f['Discharge Capacity (Ah)'].iloc[max(0,a-1)]);qd+=float(s['Discharge Capacity (Ah)'].iloc[0])-base
        labels=1-(qd-qc)/qref
        invalid=(labels<0)|(labels>1)|~np.isfinite(labels);labels[invalid]=np.nan
        absolute=s['Test Time (s)'].to_numpy(np.float64);st=absolute-absolute[0]
        cur=-s['Current (A)'].to_numpy(np.float64);vol=s['Voltage (V)'].to_numpy(np.float64)
        if not np.isfinite(cur).all() or not np.isfinite(vol).all():out.update(status='EXCLUDED',reason='nonfinite_input');continue
        integrated=np.r_[0.,np.cumsum(np.diff(st)*(cur[:-1]+cur[1:])*.5/3600)]
        discrepancy=float(np.max(np.abs((qd-qc)-(qd[0]-qc[0])-integrated)))
        if discrepancy>.02*nominal:out.update(status='EXCLUDED',reason='dynamic_counter_integral_disagreement',max_ah=discrepancy);continue
        out.update(status='QUALIFIED',counter_resets_discharge=rd,counter_resets_charge=rc,invalid_soc_rows=int(invalid.sum()),max_integral_disagreement_ah=discrepancy)
        rid=f'{cell}/{source_sha[:16]}/{profile}'
        yield {'family':'Wang2024','cell_id':cell,'record_id':rid,'group_id':source_sha,'condition':f'{nominal:g}Ah/{temp}C/{profile}',
          't_s':st,'voltage_v':vol,'current_a':cur,'temperature_c':s['Aux_Temperature_1 (C)'].to_numpy(np.float64),'nominal_capacity_ah':nominal,
          'metadata':{'source_member':member,'source_sha256':source_sha,'source_temperature_c':temp,'source_profile':profile,
           'feature_origin_s':0.,'reference_candidate':{'candidate':False,'complete':False},'ageing_soh_eligible':False,
           'calibration_capacity_label_only_ah':qref,'calibration_step':refstep,'preceding_charge_step':charge,
           'soc_reference':{'values':labels,'usable':True,'primary_ranking_eligible':True,'initial_soc':1.,
             'definition':'same-temperature same-session measured0.2C capacity and measured signed Ah counters after verified full charge',
             'limitation':'charge balance assumes unity coulombic efficiency and unchanged capacity during the session; no independent SoC sensor',
             'capacity_is_not_input':True,'source':'https://zenodo.org/records/13836819'}}}

def iter_records(path,*,source_root,audit):
    path=Path(path);member=path.relative_to(source_root).as_posix();blob=path.read_bytes();digest=hashlib.sha256(blob).hexdigest()
    audit.update(member=member,source_sha256=digest,bytes=len(blob));del blob
    yield from records_from_frame(read_frame(path),member,digest,audit)
