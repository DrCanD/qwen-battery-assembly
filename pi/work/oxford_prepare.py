from dynamic_prepare import WORK, OLD, cf, wire
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import pandas as pd
from scipy.io import loadmat
import kit_checkup_features as kit

AREA=WORK/'oxford'
AREA.mkdir(exist_ok=True)
NOM=.740
SOURCE=3.
protocol=json.loads((WORK.parent/'outputs/04_aktarim_protokolu.json').read_text())


def channels(raw):
    t,v,q,T=(np.asarray(raw[k],float).reshape(-1) for k in ('t','v','q','T'))
    if not all(np.isfinite(k).all() for k in (t,v,q,T)) or len(t)<2 or np.any(np.diff(t)<0):
        raise ValueError('invalid_chronology_or_channels')
    keep=np.r_[np.diff(t)>0,True]
    absolute=t[keep]
    return absolute,(absolute-absolute[0])*86400.,v[keep],q[keep]/1000.,T[keep]


def get_features(ch,dis):
    abs_c,tc,vc,qc,Tc=channels(ch)
    abs_d,t,v,qd,T=channels(dis)
    if abs_c[-1]>abs_d[0]:raise ValueError('prior_charge_chronology')
    if vc[-1]<4.15 or v[0]<4.05 or v[-1]>2.85:raise ValueError('voltage_gate')
    draw=qd[0]-qd
    if t[-1]<300 or draw[-1]<=0 or np.max(np.maximum.accumulate(draw)-draw)>.01*NOM:raise ValueError('incomplete_or_reset')
    charge_i=np.r_[NOM,np.diff(qc)/np.diff(tc)*3600.]*(SOURCE/NOM)
    dis_i=np.r_[.040,np.diff(draw)/np.diff(t)*3600.]*(SOURCE/NOM)
    charge=dict(t_s=tc,voltage_v=vc,current_a=-charge_i,temperature_c=Tc)
    fields=cf.charge_signature([charge])
    part=kit.measured_partial(np.column_stack([tc,vc,charge_i,Tc]))
    fields.update(part)
    fields.update({'l_'+k[2:]:v for k,v in part.items()})
    fields['k_runs']=1
    pre=t<=300
    fields.update(cf.prefix_signature(t[pre],v[pre],dis_i[pre],T[pre],draw[pre]*(SOURCE/NOM),300))
    for s in (10,30,60,120,180,240,300):
        fields[f'k_prefix_v{s}']=np.median(v[t<=s][-4:])
    return fields,t,draw


def prepare():
    data=loadmat(WORK/'Oxford.mat',simplify_cells=True)
    support=protocol['nested_support_record_order']
    labels,rows,exclusions=[],[],[]
    cols=json.loads((WORK/'regression/KIT_cols.json').read_text())
    for cell in [*protocol['calibration_cells'],*protocol['test_cells']]:
        seen=set()
        for cycle,record in sorted(data[cell].items()):
            rid=cell+'/'+cycle
            is_support=cell in protocol['calibration_cells']
            if is_support and rid not in support:continue
            try:
                ch,dis=record['C1ch'],record['OCVdc']
                digest=hashlib.sha256()
                for curve in [ch,dis]:
                    for field in ['v','q','T']:digest.update(np.asarray(curve[field],dtype='<f8').tobytes())
                if digest.hexdigest() in seen:raise ValueError('duplicate_paired_waveform')
                fields,t,draw=get_features(ch,dis)
                seen.add(digest.hexdigest())
            except (ValueError,KeyError) as e:
                exclusions.append(dict(record=rid,reason=str(e)))
                continue
            idx=len(rows)
            # No full capacity, cycle, identifier or label is passed to either model.
            rows.append(fields)
            np.savez_compressed(AREA/f'{idx:03d}.npz',t=t,draw=draw)
            labels.append(dict(index=idx,cell=cell,record=rid,split='support' if is_support else 'test',
                               measured_ah=draw[-1],features_observed=sum(np.isfinite(fields.get(k,np.nan)) for k in cols),
                               reg_features=len(cols),samples=len(t),duration_s=t[-1]))
    manifest=pd.DataFrame(labels)
    assert set(manifest.loc[manifest.split=='support','record'])==set(support)
    manifest.to_csv(AREA/'records.csv',index=False)
    pd.DataFrame(exclusions,columns=['record','reason']).to_csv(AREA/'exclusions.csv',index=False)
    qwen=wire(rows)
    phys=np.column_stack([pd.DataFrame(rows).reindex(columns=cols).to_numpy(float),np.zeros(len(rows))]).astype('<f8')
    qwen.tofile(AREA/'qwen.f32')
    phys.tofile(AREA/'reg.f64')
    (AREA/'identity.json').write_text(json.dumps(dict(raw_sha256=cf.digest(WORK/'Oxford.mat'),records=manifest.groupby(['split','cell']).size().to_dict().__str__(),excluded=exclusions),indent=2))
    print(manifest.groupby(['split','cell']).size(),Counter(r['reason'] for r in exclusions),flush=True)

if __name__=='__main__':
    prepare()
