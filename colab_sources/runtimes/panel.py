"""Frozen NASM readout transfer and separately prespecified runtime-matched calibration."""
from benchmark import *
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
import joblib, struct, zipfile, hashlib
from threadpoolctl import threadpool_limits
def trace_binary():
    s=(W/'battery_llama.cpp').read_text()
    def edit(old,new):
        nonlocal s
        assert s.count(old)==1,old;s=s.replace(old,new)
    edit('int k,const F& states){','int k,const F& states,float* projected=nullptr){')
    edit('double sum=h.bias[k];','if(projected)std::copy(z.begin(),z.end(),projected);\n    double sum=h.bias[k];')
    edit('F x(215),in(T*E),out(9*E);','F x(215),in(T*E),out(9*E),projected(3*Z); bool trace=mode=="pool-trace"||mode=="stock-trace";')
    edit('mode=="pool"||mode=="states"','mode=="pool"||mode=="pool-trace"||mode=="states"')
    edit('estimate(head,k,out);','estimate(head,k,out,trace?projected.data()+k*Z:nullptr);')
    edit('send(answer,sizeof(answer));','send(answer,sizeof(answer));if(trace)send(projected.data(),3*Z*sizeof(float));')
    src=W/'battery_trace.cpp';src.write_text(s)
    run(['g++','-O3','-march=native','-std=c++17','-I'+str(R/'include'),'-I'+str(R/'ggml/include'),src,'-L'+str(LIB),'-Wl,-rpath,'+str(LIB),'-lllama','-lggml','-lggml-base','-o',W/'battery-trace'])
def cry(ds,mode,nt=1,head=None):
    cmd=args(ds,mode+'-trace',nt);cmd[0]=str(W/'battery-trace')
    if head:cmd[2]=str(head)
    return cmd
def project(records,xs,ds,split,mode):
    sub=O/('representations_'+split+'_'+ds);sub.mkdir(exist_ok=True)
    aff=sorted(os.sched_getaffinity(0))[:1]
    h=Service(cry(ds,mode),aff,split+'_'+ds,16+3*432*4)
    outputs=[];zs=[]
    identity=json.loads((O/'method_lock.json').read_text())['gguf']+sha(W/'battery_trace.cpp')+sha(W/(ds+'.head'))
    try:
        for i in range(0,len(xs),32):
            ids=records[i:i+32];p=sub/f'{i:05d}.npz'
            if p.exists():
                with np.load(p,allow_pickle=False) as f:
                    assert np.array_equal(f['ids'],ids) and str(f['identity'])==identity
                    pred=f['pred'];z=f['z']
            else:
                pred=[];z=[]
                for x in xs[i:i+32]:
                    b=h.infer(x);pred.append(np.frombuffer(b[:16],'<f8'));z.append(np.frombuffer(b[16:],'<f4').reshape(3,432))
                pred=np.array(pred);z=np.array(z)
                assert np.isfinite(pred).all() and np.isfinite(z).all()
                t=p.with_suffix('.part')
                with t.open('wb') as f:np.savez_compressed(f,pred=pred,z=z,ids=ids,identity=identity)
                t.replace(p)
            outputs.append(pred);zs.append(z)
            save(O/'panel_progress.json',dict(dataset=ds,split=split,done=min(i+32,len(xs)),total=len(xs)))
    finally:h.close()
    return np.concatenate(outputs),np.concatenate(zs)
def fixed_training(ds):
    old=json.loads((OLD/(ds+'_readout_lock.json')).read_text())
    ids=old['training_ids']
    read=lambda p:json.loads(p.read_text())
    if ds=='XJTU':
        root=O.parent/'XJTU_iki_hedef_bir_puan_v1';m=snippets('xjtu_capacity_models.py',['table'],GOAL=root,digest=sha,readj=read)
        allrows=m.table('dev')
    else:
        root=O.parent/'KIT_WLTP_iki_hedef_v1';m=snippets('kit_capacity_experiment.py',['table'],ROOT=root,wave=SimpleNamespace(js=read,digest=sha));allrows=m.table('dev')
    d=allrows.set_index('record',drop=False).loc[ids].reset_index(drop=True);assert len(d)==len(ids) and not d.record.duplicated().any()
    q=snippets('xjtu_qwen_capacity.py',['groups','units','numeric_groups'])
    wire=snippets('deployment.py',['wire'],qm=q).wire
    return d,wire(d)
def calibrated_head(ds,models):
    original=(W/(ds+'.head')).read_bytes();dims=struct.unpack_from('<7I',original,8)
    count=struct.unpack_from('<I',original,36)[0]
    offset=48+8*1024*4;out=bytearray(original[:offset]);bias=[];gamma=[]
    for m in models:
        length=(sum(dims)*1024+3*1024*144)*4;out+=original[offset:offset+length];offset+=length
        if len(m)==5:
            mu,sd,phi,lin,reg=m;co=.008*(phi.normalization_.astype(float).T@reg.coef_.astype(float).reshape(-1));centers=phi.components_
            assert len(co)==count
            coef=.002*lin.coef_.reshape(-1);b=.002*float(lin.intercept_)+.008*float(reg.intercept_);g=-float(phi.gamma)
        else:
            mu,sd,reg=m;co=centers=np.zeros(1);coef=reg.coef_.reshape(-1);b=float(reg.intercept_);g=0.;assert count==0
        for array in [mu,sd,coef,centers,co]:
            raw=np.ascontiguousarray(array,dtype='<f8').tobytes();out+=raw;offset+=len(raw)
        bias.append(b);gamma.append(g)
    for vals in [bias,gamma]:out+=struct.pack('<3d',*vals)
    assert len(out)==len(original)
    path=W/(ds+'_calibrated.head');path.write_bytes(out);shutil.copyfile(path,O/path.name);return path
def train(mode):
    p=O/'calibration_recipe.json'
    recipe=dict(algorithms={'KIT':'ridge: alpha=.02*sum(weights)','XJTU':'previous Nystroem plus ridge: original fit_readout'},selection='family fixed by NASM development study, same labelled records, no test observations',training_lock={d:sha(OLD/(d+'_readout_lock.json')) for d in DSETS},fit_code=sha(Path(__file__)))
    save(p,recipe)
    q=snippets('xjtu_qwen_capacity.py',['fit_readout','predict_readout'],Ridge=Ridge,Nystroem=Nystroem)
    a=snippets('adapt.py',['fit','apply'],qm=q,Ridge=Ridge)
    wgt=snippets('xjtu_capacity_models.py',['weight']).weight
    out={};allmodels={}
    for ds in DSETS:
        d,x=fixed_training(ds);ys=d.y_soh.to_numpy();weights=wgt(d)
        typ='ridge' if ds=='KIT' else 'original_head';ids=d.record.to_numpy(dtype=str)
        p,z=project(ids,x,ds,'dev',mode)
        direct=single(args(ds,mode),x[:2],2,'<f8')
        assert np.array_equal(direct,p[:2])
        ms=[a.fit(typ,z[:,k],ys,weights,s) for k,s in enumerate([261129,261130,261131])]
        new=calibrated_head(ds,ms)
        cmd=args(ds,mode);cmd[2]=str(new)
        smoke=single(cmd,x[:2],2,'<f8')
        approx=np.mean([a.apply(typ,m,z[:2,k]) for k,m in enumerate(ms)],axis=0)
        assert np.max(np.abs(smoke[:,1]-approx))<1e-5,(smoke[:,1],approx)
        out[ds]=dict(head_sha=sha(new),records=len(d),physical_cells=int(d.cell.nunique()),training_id_sha=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),family=typ,portable_prediction_max_delta_pp=float(100*np.max(abs(smoke[:,1]-approx))))
        allmodels[ds]=(ids,typ,ms)
    save(O/'calibration_lock.json',out);return allmodels,a
def contrasts(cells,ds):
    base=cells[cells.model=='NASM'].set_index('cell');rng=np.random.default_rng(20261130);inds=rng.integers(len(base),size=(10000,len(base)))
    rows=[]
    for other in ['llama_fixed','llama_calibrated']:
        part=cells[cells.model==other].set_index('cell').loc[base.index]
        for v in ['soc','soh']:
            dif=part[v].to_numpy()-base[v].to_numpy();lo,hi=np.quantile(dif[inds].mean(1),[.025,.975])
            rows.append(dict(dataset=ds,model=other,target=v,delta_pp=dif.mean(),lo=lo,hi=hi))
    return rows
def panel():
    cfg=json.loads((O/'method_lock.json').read_text());mode=cfg['llama_mode'];trace_binary()
    models,fn=train(mode)
    dsets,cm=tables('test');base_receipt=json.loads((OLD/'full_study_complete.json').read_text())
    cells=[];summary=[];contr=[];checks=[];disagreement=[]
    for ds,(d,x) in dsets.items():
        ids,kind,ms=models[ds];assert set(ids).isdisjoint(d.record) and set(d.cell).isdisjoint(fixed_training(ds)[0].cell)
        path=OLD/(ds+'_standalone_predictions.csv.gz');assert sha(path)==base_receipt['sha256'][path.name]
        native=pd.read_csv(path);assert np.array_equal(native.record,d.record)
        pred,z=project(d.record.to_numpy(dtype=str),x,ds,'test',mode)
        hp=np.mean([fn.apply(kind,m,z[:,k]) for k,m in enumerate(ms)],axis=0)
        sp=np.clip(1-x[:,-1].astype(float)/((3. if ds=='KIT' else 2.)*np.clip(hp,.1,1.4)),0.,1.)
        alternate=np.column_stack([sp,hp])
        choose=np.concatenate([ix[np.unique(np.rint(np.linspace(0,len(ix)-1,3)).astype(int))] for ix in d.groupby('cell',sort=True).indices.values()])
        newasm=single(args(ds,'NASM'),x[choose],2,'<f8');newllama=single(args(ds,mode),x[choose],2,'<f8')
        cmd=args(ds,mode);cmd[2]=str(W/(ds+'_calibrated.head'));actual=single(cmd,x[choose],2,'<f8')
        compare=native[['soc','soh']].to_numpy()
        assert np.max(np.abs(newasm-compare[choose]))<1e-10 and np.array_equal(newllama,pred[choose]) and np.max(abs(actual-alternate[choose]))<1e-5
        checks.append(dict(dataset=ds,checked=len(choose),native_records=len(d),native_saved_sha=sha(path),NASM_delta_pp=100*float(np.max(abs(newasm-compare[choose]))),llama_fixed_delta_pp=100*float(np.max(abs(newllama-pred[choose]))),llama_calibrated_delta_pp=100*float(np.max(abs(actual-alternate[choose])))))
        physical=pd.read_csv(OLD/(ds+'_native_predictions.csv.gz')).set_index('record').loc[d.record]
        physical=physical[['NASM_Q8_physical_soc','NASM_Q8_physical_soh']].to_numpy()
        df=d[['cell','record','y_soc','y_soh','draw_ah']].copy()
        this=[]
        for name,pair in [('NASM',compare),('llama_fixed',pred),('llama_calibrated',alternate),('telemetry_baseline',physical)]:
            df[name+'_soc']=pair[:,0];df[name+'_soh']=pair[:,1]
            metrics,c=cm.metrics(d,pair[:,0],pair[:,1]);summary.append(dict(dataset=ds,model=name,**metrics));this.append(c.assign(dataset=ds,model=name))
            if name.startswith('llama'):
                for k,target in enumerate(['soc','soh']):
                    absd=100*np.abs(pair[:,k]-compare[:,k]);disagreement.append(dict(dataset=ds,model=name,target=target,p50=np.median(absd),p95=np.quantile(absd,.95),maximum=absd.max()))
        cc=pd.concat(this,ignore_index=True);cells.append(cc);contr.extend(contrasts(cc,ds))
        df.to_csv(O/(ds+'_predictions.csv.gz'),index=False)
        pd.DataFrame(summary).to_csv(O/'scores.csv',index=False);pd.concat(cells).to_csv(O/'cells.csv',index=False)
        pd.DataFrame(contr).to_csv(O/'paired_intervals.csv',index=False);pd.DataFrame(disagreement).to_csv(O/'prediction_disagreement.csv',index=False)
        pd.DataFrame(checks).to_csv(O/'fresh_replays.csv',index=False)
        print('TEST DONE',ds,[r for r in summary if r['dataset']==ds],flush=True)
    save(O/'scoring_complete.json',dict(records=sum(len(d) for d,_ in dsets.values()),cells=sum(d.cell.nunique() for d,_ in dsets.values()),scores_sha=sha(O/'scores.csv'),predictions={ds:sha(O/(ds+'_predictions.csv.gz')) for ds in DSETS}))
if __name__=='__main__':
    with threadpool_limits(1):panel()
