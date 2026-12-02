"""Measure the resident ExecuTorch path from one telemetry row to both scalar estimates."""
from bootstrap import W,O,R,save,run
from pathlib import Path
import ctypes, os, sys, json, subprocess, time
def compile_io():
    s=(W/'battery_llama.cpp').read_text().split('struct Capture{')[0]
    s+='''
extern "C" void* battery_open(const char* path){return new Head(path);}
extern "C" void battery_close(void* p){delete static_cast<Head*>(p);}
extern "C" void battery_embed(void* ptr,const float* x,float* dest){
    const Head& h=*static_cast<Head*>(ptr);F y(T*E);
    for(int k=0;k<3;k++){embeds(h,k,x,y);std::copy(y.begin(),y.end(),dest+k*T*E);}
}
extern "C" void battery_finish(void* ptr,const float* hs,float draw,double* answer){
    const Head& h=*static_cast<Head*>(ptr);double sum=0.;F y(9*E);
    for(int k=0;k<3;k++){std::copy_n(hs+k*9*E,9*E,y.data());sum+=estimate(h,k,y);}
    sum/=3.;answer[0]=std::clamp(1.-double(draw)/(h.nominal*std::clamp(sum,.1,1.4)),0.,1.);answer[1]=sum;
}
'''
    p=W/'edge_io_lib.cpp';p.write_text(s)
    run(['g++','-O3','-march=native','-shared','-fPIC','-std=c++17','-I'+str(R/'include'),'-I'+str(R/'ggml/include'),p,'-o',W/'libbatteryio.so'])
def worker(ds):
    import numpy as np,torch
    from executorch.runtime import Runtime
    torch.set_num_threads(1)
    lib=ctypes.CDLL(str(W/'libbatteryio.so'));fp=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.battery_open.argtypes=[ctypes.c_char_p];lib.battery_open.restype=ctypes.c_void_p
    lib.battery_close.argtypes=[ctypes.c_void_p];lib.battery_close.restype=None
    lib.battery_embed.argtypes=[ctypes.c_void_p,fp,fp];lib.battery_embed.restype=None
    lib.battery_finish.argtypes=[ctypes.c_void_p,fp,ctypes.c_float,dp];lib.battery_finish.restype=None
    head=lib.battery_open(os.fsencode(str(W/(ds+'.head'))))
    methods=[];programs=[]
    for i in range(28):
        p=Runtime.get().load_program(str(W/'executorch_programs'/f'block{i:02d}.pte'));programs.append(p);methods.append(p.load_method('forward'))
    x0=np.empty((3,8,1024),dtype='f4');states=np.empty((3,9,1024),dtype='f4');answer=np.empty(2,dtype='f8')
    @torch.no_grad()
    def infer(x):
        lib.battery_embed(head,x,x0);hidden=torch.from_numpy(x0)
        for i,m in enumerate(methods):
            hidden=m.execute([hidden])[0]
            if i==13:states[:,8]=hidden[:,7].numpy()
        states[:,:8]=hidden.numpy()
        lib.battery_finish(head,states,float(x[-1]),answer);return answer.copy()
    dev=np.fromfile(W/(ds+'_development.f32'),dtype='<f4').reshape(-1,215)
    for row in dev[:2]:infer(row)
    rng=np.random.default_rng(20261130);obs=[];values=[]
    for rep in range(8):
        for j in rng.permutation(len(dev)):
            t=time.perf_counter_ns();pair=infer(dev[j]);dt=(time.perf_counter_ns()-t)/1e6
            obs.append(dict(dataset=ds,mode='ExecuTorch_XNNPACK',threads=1,repeat=rep,row=int(j),ms=dt));values.append(pair)
    mem=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))/1024
    check=np.fromfile(W/(ds+'_et_timing_audit.f32'),dtype='<f4').reshape(-1,215)
    expect=np.load(W/(ds+'_et_timing_expect.npy'));delta=float(np.max(abs(np.stack([infer(v) for v in check])-expect))*100)
    assert delta<.001,delta
    lib.battery_close(head)
    save(O/('et_latency_'+ds+'.json'),dict(physical_budget='one logical CPU, one physical record, three internal projection sequences grouped; 28 resident ET programs',n=len(obs),p50_ms=float(np.median([o['ms'] for o in obs])),p95_ms=float(np.quantile([o['ms'] for o in obs],.95)),peak_MiB=mem,correctness_replay_max_pp=delta,raw=obs))
def main():
    from qualify import tables
    import numpy as np,pandas as pd
    compile_io();sets,_=tables('test')
    for ds,(d,x) in sets.items():
        pos=np.array([0,len(d)//2]);x[pos].tofile(W/(ds+'_et_timing_audit.f32'))
        got=pd.read_csv(O/(ds+'_et_predictions.csv.gz'));assert np.array_equal(got.record,d.record)
        np.save(W/(ds+'_et_timing_expect.npy'),got[['ET_fixed_soc','ET_fixed_soh']].to_numpy()[pos])
        run(['taskset','-c',str(min(os.sched_getaffinity(0))),W/'et-venv/bin/python','-u',W/'et_bench.py',ds])
    data=[json.loads((O/('et_latency_'+ds+'.json')).read_text()) for ds in sets]
    pd.DataFrame([{k:v for k,v in a.items() if k!='raw'}|{'dataset':ds} for ds,a in zip(sets,data)]).to_csv(O/'et_latency.csv',index=False)
    save(O/'et_timing_complete.json',dict(records=sum(x['n'] for x in data),cpu=min(os.sched_getaffinity(0))))
if __name__=='__main__':
    if len(sys.argv)>1:worker(sys.argv[1])
    else:
        while not all((O/f).exists() for f in ['et_complete.json','arm_panel_complete.json','stream_complete.json']):time.sleep(15)
        main()
