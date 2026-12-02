"""Physical Raspberry Pi timing, single-thread accuracy and energy benchmarks."""
import collections
import contextlib
import csv
import json
import math
import os
import random
import selectors
import statistics
import struct
import subprocess
import time
from pathlib import Path
from device import WIRE_BYTES, deployment, identity, payload, platform_readings, require_pi, save, sha_file, BUNDLE
import energy
import pi_glibc

def percentile(values, q):
    x=sorted(values)
    rank=(len(x)-1)*q
    lower=math.floor(rank)
    return x[lower]+(x[min(lower+1,len(x)-1)]-x[lower])*(rank-lower)

class Engine:
    def __init__(self,base,model,ds,mode,cpus,log):
        self.log=log
        engine,env,_=pi_glibc.launch(base)
        cmd=['taskset','-c',','.join(map(str,cpus)),*engine,str(model),str(base/(ds+'.head')),str(len(cpus)),mode]
        with log.open('ab') as err:
            self.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,env=env,bufsize=0)
        self.selector=selectors.DefaultSelector()
        self.selector.register(self.p.stdout,selectors.EVENT_READ)
    def infer(self,raw):
        if len(raw)!=WIRE_BYTES:
            raise ValueError('Wrong wire record size')
        try:
            self.p.stdin.write(raw)
            self.p.stdin.flush()
            out=b''
            while len(out)<16:
                if not self.selector.select(timeout=150):
                    raise TimeoutError('No response from battery-llama within 150 s')
                b=os.read(self.p.stdout.fileno(),16-len(out))
                if not b:
                    raise EOFError('battery-llama stopped')
                out+=b
        except (OSError,EOFError,TimeoutError) as e:
            raise RuntimeError(str(e)+'\n'+self.log.read_text(errors='replace')[-1400:]) from e
        soc,soh=struct.unpack('<dd',out)
        if not (math.isfinite(soc) and math.isfinite(soh) and 0<=soc<=1):
            raise ValueError('The runtime returned an invalid state')
        return soc,soh
    def peak(self):
        lines=Path('/proc/{}/status'.format(self.p.pid)).read_text().splitlines()
        return int(next(x.split()[1] for x in lines if x.startswith('VmHWM:')))/1024
    def __enter__(self):
        return self
    def __exit__(self,typ,exc,tb):
        self.selector.close()
        with contextlib.suppress(BrokenPipeError,OSError):
            self.p.stdin.close()
        try:
            rc=self.p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.p.kill()
            rc=self.p.wait()
        self.p.stdout.close()
        if rc and typ is None:
            raise RuntimeError('battery-llama exited with code '+str(rc))

def block(data,i):
    return data[i*WIRE_BYTES:(i+1)*WIRE_BYTES]
def writer(path,fields):
    f=path.open('w',encoding='utf8',newline='')
    w=csv.DictWriter(f,fieldnames=fields)
    w.writeheader()
    return f,w
def compare(rows):
    by_cell=collections.defaultdict(list)
    for r in rows:
        by_cell[r['cell']].append(r)
    result={}
    for target in ['soc','soh']:
        errors=[statistics.mean(100*abs(float(r['pi_'+target])-float(r['y_'+target])) for r in group) for group in by_cell.values()]
        result[target+'_mae_pp']=statistics.mean(errors)
        result[target+'_worst_cell_mae_pp']=max(errors)
        result[target+'_max_abs_x86_delta_pp']=max(100*abs(float(r['pi_'+target])-float(r['x86_'+target])) for r in rows)
        paired=[100*abs(float(r['pi_'+target])-float(r['arm_'+target])) for r in rows if r['arm_'+target]!='']
        if paired:
            result[target+'_max_abs_qemu_delta_pp']=max(paired)
    both=sum(all(statistics.mean(100*abs(float(r['pi_'+s])-float(r['y_'+s])) for r in g)<1 for s in ('soc','soh')) for g in by_cell.values())
    return dict(n=len(rows),cells=len(by_cell),both_cells_below_one=both,**result)

def accuracy(run,ds,indices,panels,eng,kind):
    rows,data=panels[ds]
    fields=[*rows[0], 'pi_soc','pi_soh']
    f,w=writer(run/(ds+'_'+kind+'_predictions.csv'),fields)
    results=[]
    with f:
        for count,i in enumerate(indices,1):
            soc,soh=eng.infer(block(data,i))
            r=dict(rows[i],pi_soc=soc,pi_soh=soh)
            w.writerow(r)
            results.append(r)
            if count%50==0 or count==len(indices):
                f.flush()
                print(f'{ds} {kind}: {count}/{len(indices)}',flush=True)
    return compare(results)

def run_study(run,board_power_path):
    require_pi()
    meta,panels=payload()
    base,model=deployment(meta)
    machine=identity()
    cpus=machine['affinity']
    nthreads=list(dict.fromkeys([1,min(4,len(cpus))]))
    status=lambda stage:save(run/'progress.json',dict(stage=stage,pid=os.getpid()))
    result=dict(physical=True,board=machine,package_sha256=sha_file(BUNDLE),archive_sha256=meta['archive_sha'],
                model_sha256=meta['gguf'],binary_sha256=meta['binary'],mode=meta['mode'],engine='llama.cpp Q8',
                elapsed_scope='prepared 215 float32 values through the SoC and SoH response, 3 projections, warm process',
                tests_complete=False,accuracy={},panel={},latency=[],energy=[],development={})
    save(run/'summary.json',result)
    status('ARM64 çalışma kütüphaneleri denetleniyor')
    result['runtime_abi']=pi_glibc.dependency_check(base)
    save(run/'summary.json',result)
    dslist=['KIT','XJTU']
    for ds in dslist:
        dev=(base/(ds+'_four.f32')).read_bytes()
        with (base/(ds+'_reference.csv')).open(newline='') as f:
            ref=list(csv.DictReader(f))
        status(ds+' geliştirme kayıtları')
        with Engine(base,model,ds,meta['mode'],cpus[:1],run/(ds+'.stderr.log')) as eng:
            diffs=[]
            for i,r in enumerate(ref):
                pred=eng.infer(block(dev,i))
                diffs.append([100*(p-float(r['aarch64_'+s])) for p,s in zip(pred,['soc','soh'])])
                if ds==dslist[0] and i==0:
                    first=dict(dataset=ds,record=r['record'],pi_soc=pred[0],pi_soh=pred[1],
                               qemu_soc=float(r['aarch64_soc']),qemu_soh=float(r['aarch64_soh']),
                               max_abs_qemu_delta_pp=max(map(abs,diffs[-1])))
                    result['preflight']=first
                    save(run/'preflight.json',first)
                    save(run/'summary.json',result)
                    print(f'Kartta ilk kestirim ({ds}): SoC %{100*pred[0]:.3f}, SoH %{100*pred[1]:.3f}.',flush=True)
            result['development'][ds]=dict(n=len(ref),qemu_max_abs_delta_pp=[max(abs(v[j]) for v in diffs) for j in [0,1]])
            status(ds+' held-out panel')
            result['panel'][ds]=accuracy(run,ds,meta['datasets'][ds]['panel_indices'],panels,eng,'panel')
        save(run/'summary.json',result)
    rawf,raww=writer(run/'latency_observations.csv',['dataset','threads','repeat','record','ms'])
    schedules={ds:[] for ds in dslist}
    for ds in dslist:
        rng=random.Random(46987+dslist.index(ds))
        for rep in range(8):
            seq=list(range(4))
            rng.shuffle(seq)
            schedules[ds].extend((rep,i) for i in seq)
    with rawf:
        for pos,ds in enumerate(dslist):
            threads=nthreads if pos==0 else list(reversed(nthreads))
            dev=(base/(ds+'_four.f32')).read_bytes()
            with (base/(ds+'_reference.csv')).open(newline='') as f:
                ref=list(csv.DictReader(f))
            for nt in threads:
                status(f'{ds} timing {nt} threads')
                before=platform_readings()
                with Engine(base,model,ds,meta['mode'],cpus[:nt],run/(ds+'.stderr.log')) as eng:
                    for i in range(2):
                        eng.infer(block(dev,i))
                    ms=[]
                    for rep,i in schedules[ds]:
                        x=block(dev,i)
                        clock=time.perf_counter_ns()
                        eng.infer(x)
                        elapsed=(time.perf_counter_ns()-clock)/1e6
                        raww.writerow(dict(dataset=ds,threads=nt,repeat=rep,record=ref[i]['record'],ms=elapsed))
                        ms.append(elapsed)
                    rawf.flush()
                    item=dict(dataset=ds,threads=nt,cpus=cpus[:nt],n=len(ms),p50_ms=percentile(ms,.5),p95_ms=percentile(ms,.95),
                              max_ms=max(ms),peak_engine_RSS_MiB=eng.peak(),before=before,after=platform_readings())
                    result['latency'].append(item)
                    print(f'{ds} {nt} threads: p50={item["p50_ms"]:.1f} ms, p95={item["p95_ms"]:.1f} ms, peak={item["peak_engine_RSS_MiB"]:.1f} MiB',flush=True)
                    save(run/'summary.json',result)
                    status(f'{ds} energy {nt} threads')
                    measures=[block(dev,i) for i in (0,1,2,3,3,2,1,0)]
                    er=energy.measure(eng,measures,board_power_path,run/f'{ds}_{nt}t_power.csv')
                    result['energy'].append(dict(dataset=ds,threads=nt,**er))
                    save(run/'summary.json',result)
    for ds in dslist:
        status(ds+' full test, one thread')
        with Engine(base,model,ds,meta['mode'],cpus[:1],run/(ds+'.stderr.log')) as eng:
            n=meta['datasets'][ds]['records']
            result['accuracy'][ds]=accuracy(run,ds,range(n),panels,eng,'full')
        save(run/'summary.json',result)
    result['tests_complete']=True
    result['whole_board_energy_available']=bool(result['energy']) and all(e.get('available') and e.get('scope')=='whole_board_input' for e in result['energy'])
    save(run/'summary.json',result)
    status('complete')
    return result
