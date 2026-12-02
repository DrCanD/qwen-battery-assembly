"""AArch64 functional comparison on the middle record of every held-out physical cell."""
from benchmark import *
import tarfile
def main():
    save(O/'arm_panel_lock.json',dict(selection='one middle record in original locked ordering per physical held-out cell; both fixed readouts; no labels used for selection',prediction='portable AArch64 binary under QEMU vs native x86 llama.cpp with identical GGUF and head',endpoint='per-record output deltas in percentage points; no emulator timing or energy reported'))
    while not (O/'arm_complete.json').exists():time.sleep(15)
    root=W/'arm-distribution';lib=root/'lib';model=MODEL
    mode=json.loads((O/'method_lock.json').read_text())['llama_mode'];sets,cm=tables('test')
    meta=json.loads((O/'arm_complete.json').read_text());assert sha(root/'battery-llama')==meta['binary']
    outputs=[];metrics=[]
    for ds,(d,x) in sets.items():
        indices=[idx[len(idx)//2] for idx in d.groupby('cell',sort=True).indices.values()]
        sub=d.iloc[indices].reset_index(drop=True);xs=x[indices];checks=[]
        host=single(args(ds,mode),xs,2,'<f8')
        cmd=['qemu-aarch64','-cpu','max','-L','/usr/aarch64-linux-gnu','-E','LD_LIBRARY_PATH='+str(lib),str(root/'battery-llama'),str(model),str(root/(ds+'.head')),'1',mode]
        service=Service(cmd,[max(os.sched_getaffinity(0))],'arm_panel_'+ds)
        try:
            for j,rec in sub.iterrows():
                pp=O/'arm_panel_records';pp.mkdir(exist_ok=True)
                p=pp/f'{ds}_{j:02d}.json'
                if p.exists():
                    a=json.loads(p.read_text());assert a['record']==rec.record and a['elf']==meta['binary'];pred=np.array(a['prediction'])
                else:
                    pred=np.frombuffer(service.infer(xs[j]),'<f8')
                    assert np.isfinite(pred).all() and 0<=pred[0]<=1
                    save(p,dict(record=rec.record,prediction=pred.tolist(),elf=meta['binary']))
                checks.append(pred);outputs.append(dict(dataset=ds,cell=rec.cell,record=rec.record,y_soc=rec.y_soc,y_soh=rec.y_soh,x86_soc=host[j,0],x86_soh=host[j,1],arm_soc=pred[0],arm_soh=pred[1]))
                save(O/'arm_panel_progress.json',dict(dataset=ds,done=j+1,total=len(sub)))
        finally:service.close()
        aa=np.array(checks)
        for name,pred in [('arm_QEMU',aa),('x86_native',host)]:
            s,_=cm.metrics(sub,pred[:,0],pred[:,1]);metrics.append(dict(dataset=ds,engine=name,**s))
        pd.DataFrame(outputs).to_csv(O/'arm_holdout_records.csv',index=False)
    pd.DataFrame(metrics).to_csv(O/'arm_holdout_scores.csv',index=False)
    save(O/'arm_panel_complete.json',dict(heldout=len(outputs),sha=sha(O/'arm_holdout_records.csv')))
if __name__=='__main__':main()
