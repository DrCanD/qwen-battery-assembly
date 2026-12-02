"""A third, independent edge runtime. All 28 Qwen blocks use ExecuTorch programs on CPU."""
from qualify import *
import gc, hashlib, struct, importlib.metadata
import torch
from torch import nn
import torch.nn.functional as F
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.runtime import Runtime
from sklearn.linear_model import Ridge
from sklearn.kernel_approximation import Nystroem
from threadpoolctl import threadpool_limits
import panel as science
E=1024;T=8;D=W/'executorch_programs';D.mkdir(exist_ok=True)
class Block(nn.Module):
    def __init__(self,weights,params,final):
        super().__init__();self.nh,self.kv,self.hd,self.eps,theta=params;self.last=final is not None
        for k,v in weights.items():self.register_buffer(k,torch.from_numpy(v))
        if final is not None:self.register_buffer('end_norm',torch.from_numpy(final))
        angles=np.outer(np.arange(T,dtype=np.float64),theta**(-2*np.arange(self.hd//2,dtype=np.float64)/self.hd))
        self.register_buffer('cosine',torch.tensor(np.concatenate([np.cos(angles)]*2,axis=-1),dtype=torch.float32))
        self.register_buffer('sine',torch.tensor(np.concatenate([np.sin(angles)]*2,axis=-1),dtype=torch.float32))
        self.register_buffer('mask',torch.triu(torch.full((T,T),-1.e8),diagonal=1))
    def norm(self,v,w):return v*torch.rsqrt(torch.mean(v*v,dim=-1,keepdim=True)+self.eps)*w
    def rope(self,v):
        a,b=v.chunk(2,dim=-1);return v*self.cosine+torch.cat((-b,a),dim=-1)*self.sine
    def forward(self,x):
        u=self.norm(x,self.attn_norm)
        q=self.rope(self.norm(F.linear(u,self.q).reshape(3,T,self.nh,self.hd).transpose(1,2),self.qnorm))
        k=self.rope(self.norm(F.linear(u,self.k).reshape(3,T,self.kv,self.hd).transpose(1,2),self.knorm))
        v=F.linear(u,self.v).reshape(3,T,self.kv,self.hd).transpose(1,2)
        k=k.unsqueeze(2).expand(3,self.kv,self.nh//self.kv,T,self.hd).reshape(3,self.nh,T,self.hd)
        v=v.unsqueeze(2).expand(3,self.kv,self.nh//self.kv,T,self.hd).reshape(3,self.nh,T,self.hd)
        a=torch.softmax(torch.matmul(q,k.transpose(-1,-2))*(self.hd**(-.5))+self.mask,dim=-1)
        y=x+F.linear(torch.matmul(a,v).transpose(1,2).reshape(3,T,-1),self.o)
        post=self.norm(y,self.post)
        y=y+F.linear(F.silu(F.linear(post,self.gate))*F.linear(post,self.up),self.down)
        return self.norm(y,self.end_norm) if self.last else y
class Weights:
    def __init__(self):
        self.raw=np.memmap(ASML,mode='r',dtype=np.uint8)
        self.d,self.ff,self.layers,self.nh,self.kv,self.hd=struct.unpack_from('<6I',self.raw,8)
        self.base,self.stride,self.last=struct.unpack_from('<3Q',self.raw,80)
        self.eps,self.theta=struct.unpack_from('<2f',self.raw,40)
    def load(self,i):
        off=self.base+i*self.stride;pars={}
        for key,n in [('attn_norm',self.d),('qnorm',self.hd),('knorm',self.hd),('post',self.d)]:
            pars[key]=np.array(self.raw[off:off+n*4].view('<f4'));off+=4*n
        for name,rows,cols in [('q',self.nh*self.hd,self.d),('k',self.kv*self.hd,self.d),('v',self.kv*self.hd,self.d),('o',self.d,self.nh*self.hd),('gate',self.ff,self.d),('up',self.ff,self.d),('down',self.d,self.ff)]:
            off=(off+63)//64*64;nb=cols//32;size=rows*nb*34
            mat=self.raw[off:off+size].reshape(rows,-1)
            scales=mat[:,cols:].copy().view('<f2').astype('f4').reshape(rows,nb,1)
            pars[name]=np.ascontiguousarray((mat[:,:cols].view('i1').reshape(rows,nb,32)*scales).reshape(rows,cols))
            off+=size
        assert (off+63)//64*64==self.base+(i+1)*self.stride
        final=np.array(self.raw[self.last:self.last+self.d*4].view('<f4')) if i==27 else None
        return Block(pars,(self.nh,self.kv,self.hd,self.eps,self.theta),final).eval()
def export_programs(samples):
    w=Weights();stats=[];ref=torch.from_numpy(samples[0].copy())
    for i in range(28):
        model=w.load(i);p=D/f'block{i:02d}.pte';receipt=D/f'block{i:02d}.json'
        if not p.exists() or not receipt.exists():
            exported=torch.export.export(model,(ref,))
            graph=to_edge_transform_and_lower(exported,partitioner=[XnnpackPartitioner()])
            binary=graph.to_executorch();delegates=[str(a.id) for a in binary.executorch_program.execution_plan[0].delegates]
            assert any('Xnnpack' in a or 'XNNPACK' in a.upper() for a in delegates),delegates
            with p.open('wb') as f:binary.write_to_file(f)
            save(receipt,dict(delegates=delegates,sha=sha(p)))
            del graph,binary,exported
        pr=Runtime.get().load_program(str(p));method=pr.load_method('forward')
        with torch.no_grad():out=method.execute([ref])[0].clone();eager=model(ref)
        err=float(torch.max(torch.abs(out-eager)));cos=float(torch.nn.functional.cosine_similarity(out.flatten(),eager.flatten(),dim=0))
        assert torch.isfinite(out).all() and cos>.9999,(i,err,cos)
        meta=json.loads(receipt.read_text());stats.append(dict(layer=i,bytes=p.stat().st_size,eager_max_abs=err,eager_cosine=cos,delegates=','.join(meta['delegates']),sha=meta['sha']))
        ref=out.contiguous()
        del model,method,pr,eager,out;gc.collect()
        pd.DataFrame(stats).to_csv(O/'et_export.csv',index=False)
        print('ET_EXPORT',i+1,28,err,cos,flush=True)
    return stats
def finish_program():
    # Only the small, identical readout runs here. This path never creates a llama model.
    orig=(W/'battery_llama.cpp').read_text()
    tag='        Encoder encoder(argv[1]'
    assert orig.count(tag)==1
    patch='''        if(mode=="finish"||mode=="features"){
            F stream(3*9*E+1),z(3*Z);
            while(recv(stream.data(),stream.size())){
                double soh=0.;
                for(int k=0;k<3;k++){std::copy_n(stream.data()+k*9*E,9*E,out.data());soh+=estimate(head,k,out,z.data()+k*Z);}
                soh/=3.;double vals[]={std::clamp(1.-double(stream.back())/(head.nominal*std::clamp(soh,.1,1.4)),0.,1.),soh};
                if(mode=="features")send(z.data(),z.size()*sizeof(float));else send(vals,sizeof(vals));
            }
            return 0;
        }
'''
    orig=orig.replace('int k,const F& states){','int k,const F& states,float* dst=nullptr){').replace('double sum=h.bias[k];','if(dst)std::copy(z.begin(),z.end(),dst); double sum=h.bias[k];').replace(tag,patch+tag)
    p=W/'et_readout.cpp';p.write_text(orig)
    run(['g++','-O3','-march=native','-std=c++17','-I'+str(R/'include'),'-I'+str(R/'ggml/include'),p,'-L'+str(LIB),'-Wl,-rpath,'+str(LIB),'-lllama','-lggml','-lggml-base','-o',W/'battery-et-io'])
def et_input(ds,x):
    return single(args(ds,'embeds'),x,3*T*E,'<f4').reshape(len(x),3,T,E)
def et_head(ds,x,states,mode,head=None):
    cmd=args(ds,mode);cmd[0]=str(W/'battery-et-io')
    if head:cmd[2]=str(head)
    wire=np.column_stack((states.reshape(len(x),-1),x[:,-1])).astype('<f4')
    if mode=='features':return single(cmd,wire,3*432,'<f4').reshape(len(x),3,432)
    return single(cmd,wire,2,'<f8')
def forward_all(label,images,record_ids):
    folder=W/('et_'+label);folder.mkdir(exist_ok=True)
    identity=hashlib.sha256('\n'.join(record_ids).encode()).hexdigest()
    curr=np.ascontiguousarray(images);mid=None
    for i in range(28):
        p=D/f'block{i:02d}.pte';checkpoint=folder/f'layer{i:02d}.npz'
        if checkpoint.exists():
            with np.load(checkpoint,allow_pickle=False) as z:
                assert str(z['ids'])==identity
                curr=z['x'];mid=z['mid'] if 'mid' in z else None
        else:
            target=np.empty_like(curr);program=Runtime.get().load_program(str(p));m=program.load_method('forward')
            with torch.no_grad():
                for j,record in enumerate(curr):
                    target[j]=m.execute([torch.from_numpy(record)])[0].numpy()
            assert np.isfinite(target).all()
            curr=target
            if i==13:mid=curr[:,:,7,:].copy()
            if i in [6,13,20,27]:
                tmp=checkpoint.with_suffix('.part')
                with tmp.open('wb') as f:np.savez(f,x=curr,ids=identity,**({'mid':mid} if mid is not None else {}))
                tmp.replace(checkpoint)
            del m,program;gc.collect()
        save(O/'et_progress.json',dict(stage=label,layer=i+1,of=28,records=len(curr)))
    assert mid is not None
    return np.concatenate((curr,mid[:,:,None,:]),axis=2)
def evaluate():
    torch.set_num_threads(1);os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    finish_program();dev,_=tables('dev')
    sample=np.concatenate([et_input(ds,x) for ds,(d,x) in dev.items()])
    stats=export_programs(sample)
    ids=[rid for ds,(d,x) in dev.items() for rid in d.record]
    devstates=forward_all('check',sample,ids)
    measures=[]
    for j,(ds,(d,x)) in enumerate(dev.items()):
        e=devstates[4*j];native=single([W/'battery-asm.elf',ASML,'1'],sample[4*j],9*E,'<f4').reshape(3,9,E)
        cosine=(e*native).sum(2)/(np.linalg.norm(e,axis=2)*np.linalg.norm(native,axis=2))
        measures.append(dict(dataset=ds,min_cos=float(cosine.min()),mean_cos=float(cosine.mean())))
    assert min(row['min_cos'] for row in measures)>.80,measures
    recipe=dict(development=measures,blocks=len(stats),pte_bytes=sum(x['bytes'] for x in stats),weights='same ASML int8 weights and their original block scales dequantized to float32 before export, floating-point activation and linear kernels',precision='exported fp32; linked XNNPACK delegate',interface='Python schedules 28 ExecuTorch programs. All transformer layers, intermediate residual and final normalization evaluated by ExecuTorch. Original compiled telemetry and readout adapters.',samples='all 1641 held-out rows in primary native panel; same labelled development rows for separately calibrated ET head',versions={p:importlib.metadata.version(p) for p in ['executorch','torch']},program_sha=sha(O/'et_export.csv'))
    save(O/'et_lock.json',recipe)
    q=science.snippets('xjtu_qwen_capacity.py',['fit_readout','predict_readout'],Ridge=Ridge,Nystroem=Nystroem)
    fn=science.snippets('adapt.py',['fit','apply'],qm=q,Ridge=Ridge);wg=science.snippets('xjtu_capacity_models.py',['weight']).weight
    heads={};meta={}
    for ds in DSETS:
        d,x=science.fixed_training(ds);sts=forward_all('train_'+ds,et_input(ds,x),d.record.tolist())
        z=et_head(ds,x,sts,'features');kind='ridge' if ds=='KIT' else 'original_head'
        ms=[fn.fit(kind,z[:,i],d.y_soh.to_numpy(),wg(d),seed) for i,seed in enumerate([261129,261130,261131])]
        # Serialize to a distinct path so the llama calibration can run independently.
        import inspect
        code=inspect.getsource(science.calibrated_head).replace("ds+'_calibrated.head'","ds+'_et_calibrated.head'")
        env=dict(vars(science));exec(code,env)
        head=env['calibrated_head'](ds,ms);heads[ds]=head
        h=et_head(ds,x[:2],sts[:2],'finish',head)[:,1]
        expected=np.mean([fn.apply(kind,m,z[:2,i]) for i,m in enumerate(ms)],axis=0)
        assert np.max(abs(h-expected))<1.e-5
        meta[ds]=dict(records=len(d),cells=int(d.cell.nunique()),sha=sha(head),training_records=hashlib.sha256('\n'.join(d.record.tolist()).encode()).hexdigest())
        del sts,z
    save(O/'et_calibration_lock.json',meta)
    holdout,cm=tables('test');rows=[];cells=[]
    for ds,(d,x) in holdout.items():
        # Split into chunks to bound host buffers on memory-constrained Colab instances.
        data=[]
        for i in range(0,len(d),256):
            sub=d.iloc[i:i+256];xx=x[i:i+256];s=forward_all('test_'+ds+'_'+str(i),et_input(ds,xx),sub.record.tolist())
            data.append((et_head(ds,xx,s,'finish'),et_head(ds,xx,s,'finish',heads[ds])))
        result=d[['cell','record','y_soc','y_soh','draw_ah']].copy()
        for j,m in enumerate(['ET_fixed','ET_calibrated']):
            pred=np.concatenate([a[j] for a in data])
            out,c=cm.metrics(d,pred[:,0],pred[:,1]);rows.append(dict(dataset=ds,model=m,**out));cells.append(c.assign(dataset=ds,model=m))
            result[m+'_soc']=pred[:,0];result[m+'_soh']=pred[:,1]
        result.to_csv(O/(ds+'_et_predictions.csv.gz'),index=False);pd.DataFrame(rows).to_csv(O/'et_scores.csv',index=False);pd.concat(cells).to_csv(O/'et_cells.csv',index=False)
    save(O/'et_complete.json',dict(records=sum(len(d) for d,x in holdout.values()),scores=sha(O/'et_scores.csv'),programs=sha(O/'et_export.csv')))
if __name__=='__main__':
    with threadpool_limits(1):evaluate()
