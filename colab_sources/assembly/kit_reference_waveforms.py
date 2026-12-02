"""Rebuild KIT checkups and the pre-discharge observation from the pinned source."""
import argparse
import bisect
import csv
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

PROJECT = Path('/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH')
ROOT = PROJECT / 'runs/KIT_WLTP_iki_hedef_v1'
SOURCE = PROJECT.parent / 'AKIDA_All_Datasets_20261026'
BUNDLES = SOURCE / 'final_evaluation_v1/bundles'
PIN = {'zip': '78f6adede322d04e8c67d38bf1f081f130e0a823e5a2d4c5642e00fb29ec1d5c',
       'soc': 'c48b41866b5730354edfcbccb8754502d1df6cf6dc02305bed1509ddfb2866d9',
       'soh': 'de2b85c87f79aa3961f07385663897daebca99fd21e6798072dcb7b1ccaf4ad0'}
LOOKBACK = 16*3600


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def js(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def savej(p,obj):
    tmp = Path(p).with_suffix('.json.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)


def manifest(task):
    p=BUNDLES/f'KIT_WLTP_{task}'/'manifest.json'
    assert digest(p)==PIN[task],p
    return js(p)


def load_bundle(task,split,meta):
    p=BUNDLES/f'KIT_WLTP_{task}'/f'{split}.npz'
    assert digest(p)==meta['files_sha256'][p.name],p
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in ['record_id','cell_id','X','y']}


def original_adapter(dest):
    src=SOURCE/'kit_source_v1.zip'
    assert digest(src)==PIN['zip'],src
    (dest/'adapters').mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(src) as z:
        for fn in ['features.py','adapters/kit.py']:
            expected={'features.py':'005a6eeab696680690936cb8959dd897f9b831fce7fd94297053712ff334c0ce',
                      'adapters/kit.py':'714637f89cba6dd56fb46906b2792d718d7b1964cf34c87ec5477ff3cfe23da9'}[fn]
            data=z.read(fn)
            assert hashlib.sha256(data).hexdigest()==expected
            (dest/fn).write_bytes(data)
    sys.path.insert(0,str(dest))
    from adapters import kit
    import features
    return kit,features


def stage_file(meta,folder):
    source=Path(meta['source_path'])
    target=folder/source.name
    h=hashlib.sha256()
    with source.open('rb') as fi,target.open('wb') as fo:
        for b in iter(lambda:fi.read(4<<20),b''):
            fo.write(b); h.update(b)
    if target.stat().st_size!=meta['bytes'] or h.hexdigest()!=meta['sha256']:
        raise ValueError(f'Source integrity failed: {source.name}')
    return target


class Intervals:
    """Sparse byte index on the verified chronological per-cell CSV."""
    def __init__(self,path,kit):
        self.path=path
        self.cols=list(kit.RAW_COLUMNS)
        self.origin=kit.EXPERIMENT_START_UNIX+2.
        self.times=[]; self.pos=[]
        with path.open('rb') as f:
            self.header=f.readline()
            names=next(csv.reader([self.header.decode('utf-8-sig')],delimiter=';'))
            k=names.index('timestamp_s')
            for offset in range(0,path.stat().st_size,1<<20):
                f.seek(offset)
                f.readline()
                start=f.tell()
                line=f.readline()
                if line:
                    stamp=float(line.split(b';',k+1)[k].strip(b'"\r\n'))+self.origin
                    self.times.append(stamp); self.pos.append(start)
        assert np.all(np.diff(self.times)>0)

    def get(self,lo,hi):
        i=max(0,bisect.bisect_right(self.times,lo)-1)
        j=bisect.bisect_right(self.times,hi)
        end=self.pos[j] if j<len(self.pos) else self.path.stat().st_size
        with self.path.open('rb') as f:
            f.seek(self.pos[i])
            data=f.read(end-self.pos[i])
        df=pd.read_csv(io.BytesIO(self.header+data),sep=';',usecols=self.cols,dtype='float64')
        a=df.loc[:,self.cols].to_numpy(copy=True)
        assert np.isfinite(a[:,0]).all() and np.all(np.diff(a[:,0])>0)
        a[:,0]+=self.origin
        return a[(a[:,0]>=lo)&(a[:,0]<=hi)]


def extract(item,folder,kit,feat,d,work):
    cell,source=item['cell_id'],item['source_integrity']
    key=cell.split('/')[-1]
    out=folder/(key+'.npz'); audit=folder/(key+'.json')
    ident={'raw':source['raw']['sha256'],'eoc':source['eoc']['sha256'],
           'code':digest(__file__),'lookback_s':LOOKBACK}
    if out.exists() and audit.exists() and js(audit)['identity']==ident and digest(out)==js(audit)['sha256']:
        return key,'cached',js(audit)['records']
    ix=np.flatnonzero(d['cell_id']==cell)
    wanted={str(d['record_id'][i]):i for i in ix}
    assert len(ix)==len(wanted)>0
    arrays={}; names=[]; labels=[]; max_delta=0.
    with tempfile.TemporaryDirectory(dir=work,prefix=key+'_') as tmp:
        tmp=Path(tmp)
        raw=stage_file(source['raw'],tmp); eoc=stage_file(source['eoc'],tmp)
        ids=kit.cell_identity(raw)
        assert ids['cell_id']==cell and kit.cell_identity(eoc)['key']==key
        index=Intervals(raw,kit)
        refs=kit.read_references(eoc); config=kit.Config()
        for ref in refs:
            rid=key+'/eoc-'+str(ref.row_index)
            if rid not in wanted: continue
            lo=ref.available_at-ref.reported_duration_s
            a=index.get(lo-LOOKBACK-config.reference_search_padding_s,ref.available_at)
            b,_=kit.isolate_reference(a[a[:,0]>=lo-config.reference_search_padding_s],ref)
            past=a[(a[:,0]<b[0,0]) & (a[:,0]>=b[0,0]-LOOKBACK)].copy()
            b=b.copy()
            start=b[0,0]
            b[:,0]-=start; past[:,0]-=start
            assert len(past) and past[-1,0]<0 and b[0,0]==0
            j=wanted[rid]
            rec={'t_s':b[:,0],'voltage_v':b[:,1],'current_a':-b[:,2],'temperature_c':b[:,3]}
            x,_=feat.soh_features(rec)
            max_delta=max(max_delta,float(np.max(np.abs(x-d['X'][j]))))
            y=ref.capacity_ah/3.
            assert abs(d['y'][j]-y)<1e-10 and max_delta<3e-5,(rid,max_delta)
            n=len(names)
            arrays[f'b{n}']=b.astype(np.float32)
            arrays[f'a{n}']=past.astype(np.float32)
            names.append(rid); labels.append(y)
        assert set(names)==set(wanted),(key,set(wanted)-set(names))
        local=tmp/'curves.npz'
        with local.open('wb') as f:
            np.savez_compressed(f,record=np.asarray(names),health=np.asarray(labels),**arrays)
        sha=digest(local); dest=out.with_suffix('.npz.partial')
        shutil.copyfile(local,dest); dest.replace(out)
        assert digest(out)==sha
        savej(audit,{'identity':ident,'sha256':sha,'cell':cell,'records':len(names),
                     'max_frozen_prefix_abs_diff':max_delta,'wave_columns':['relative_s','voltage_V','source_current_A','temperature_C']})
    return key,'complete',len(names)


def main(split,workers=3):
    ROOT.mkdir(parents=True,exist_ok=True)
    if split=='test' and not (ROOT/'model_lock.json').exists():
        raise RuntimeError('Development model lock required')
    work=Path('/content/kit_waveform_work');work.mkdir(exist_ok=True)
    s=manifest('soh'); d=load_bundle('soh',split,s)
    cells=set(s['counts']['development_cells' if split=='dev' else 'heldout_cells'])
    assert set(d['cell_id'])==cells
    folder=ROOT/('waves_'+split);folder.mkdir(exist_ok=True)
    sources=[k for k in s['source_metadata']['source_qualification'] if k['cell_id'] in cells]
    assert len(sources)==len(cells)
    kit,feat=original_adapter(work)
    print('KIT_WAVES_START',split,len(cells),len(d['y']),flush=True)
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(extract,item,folder,kit,feat,d,work):item['cell_id'] for item in sources}
        for i,future in enumerate(as_completed(jobs),1):
            if future.exception() is not None:
                print('KIT_WAVE_ERROR',jobs[future],repr(future.exception()),flush=True)
                for waiting in jobs: waiting.cancel()
            print('KIT_WAVE',split,i,len(jobs),*future.result(),flush=True)
    savej(folder/'complete.json',{'cells':sorted(cells),'records':len(d['y']),'source':PIN,'script':digest(__file__)})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('split',choices=['dev','test'])
    parser.add_argument('--workers',type=int,default=3); args=parser.parse_args()
    main(args.split,args.workers)
