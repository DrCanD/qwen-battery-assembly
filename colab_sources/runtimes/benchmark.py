"""Paired latency from 215 prepared floats to SoC and SoH; no training or I/O to Drive inside timed spans."""
from qualify import *
import contextlib
class Service:
    def __init__(self,cmd,aff,tag,bytes_out=16):
        self.size=bytes_out
        self.debug=(W/(tag+'.stderr')).open('ab')
        self.p=subprocess.Popen(['taskset','-c',','.join(map(str,aff)),*cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.debug)
    def infer(self,x):
        self.p.stdin.write(x.tobytes());self.p.stdin.flush();b=self.p.stdout.read(self.size)
        if len(b)!=self.size:raise RuntimeError('Engine stopped: '+str(self.p.poll())+' '+Path(self.debug.name).read_text(errors='replace')[-850:])
        return b
    def memory(self):
        info=Path(f'/proc/{self.p.pid}/status').read_text().splitlines()
        return int(next(x.split()[1] for x in info if x.startswith('VmHWM:')))/1024
    def close(self):
        self.p.stdin.close();rc=self.p.wait(timeout=30);self.debug.close()
        if rc:raise RuntimeError('Exit status '+str(rc))
def benchmark():
    cfg=json.loads((O/'method_lock.json').read_text());mode=cfg['llama_mode'];dev,_=tables('dev')
    allcpu=sorted(os.sched_getaffinity(0));rng=np.random.default_rng(20261130);rows=[]
    modes=[('NASM',1), (mode,1)]
    def block(ds,d,xs,choices,count,phase):
        handles={};mem={}
        try:
            for key,nt in choices:
                h=Service(args(ds,key,nt),allcpu[:nt],'bench_'+ds+'_'+key)
                for x in xs[:2]:h.infer(x)
                handles[key,nt]=h
            for rep in range(count):
                for idx in rng.permutation(len(xs)):
                    for j in rng.permutation(len(choices)):
                        key,nt=choices[int(j)];h=handles[key,nt];t=time.perf_counter_ns()
                        h.infer(xs[idx]);ms=(time.perf_counter_ns()-t)/1e6
                        rows.append(dict(dataset=ds,mode=key,threads=nt,phase=phase,record=d.record.iloc[idx],repeat=rep,ms=ms))
            for key,h in handles.items():mem[key]=h.memory()
        finally:
            for h in handles.values():h.close()
        for a in rows:
            if a['dataset']==ds and a['phase']==phase:a['peak_MiB']=mem[a['mode'],a['threads']]
        pd.DataFrame(rows).to_csv(O/'latency_observations.csv',index=False)
    for ds,(d,xs) in dev.items():
        block(ds,d,xs,modes,8,'paired')
        more=[(mode,min(2,len(allcpu)))]
        if cfg['available_modes']['stock'] and mode!='stock':more+=[('stock',1)]
        block(ds,d,xs,more,4,'secondary')
    raw=pd.DataFrame(rows)
    latency=raw.groupby(['dataset','mode','threads','phase']).agg(n=('ms','size'),p50_ms=('ms','median'),p95_ms=('ms',lambda s:s.quantile(.95)),mean_ms=('ms','mean'),peak_MiB=('peak_MiB','max')).reset_index()
    latency['updates_per_s']=1000/latency.mean_ms;latency.to_csv(O/'latency.csv',index=False)
    print(latency.to_string(index=False),flush=True)
    save(O/'timing_complete.json',dict(observations=len(raw),repeat_records_per_dataset=4,one_thread_cpu=allcpu[0],multi_cpus=allcpu[:2],cpu_time_window='exclusive of panel, cross-build, calibration',timings_sha=sha(O/'latency_observations.csv')))
if __name__=='__main__':benchmark()
