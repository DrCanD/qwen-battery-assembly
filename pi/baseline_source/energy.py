"""Separate timed energy blocks. Never infer total-board energy from a PMIC rail sum."""
import bisect
import csv
import math
import re
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

def pmic_values(text):
    volts,amps={},{}
    for line in text.splitlines():
        match = re.fullmatch(r'\s*(\w+)_([AV])\s+(?:current|volt)\(\d+\)=([0-9.]+)([AV])\s*',line)
        if match and match[2]==match[4]:
            (volts if match[2]=='V' else amps)[match[1]]=float(match[3])
    return {k:volts[k]*amps[k] for k in sorted(volts.keys() & amps.keys())}

def sensor(path):
    if path:
        f=Path(path)
        if not f.is_absolute():
            raise ValueError('The verified whole-board sensor must have an absolute path.')
        def read():
            return {'board_input':int(f.read_text().strip())/1e6}
        read()
        return 'whole_board_input',str(f),read
    vc=shutil.which('vcgencmd')
    if not vc:
        raise OSError('vcgencmd is unavailable and no board-input sensor was specified.')
    def read():
        s=subprocess.run([vc,'pmic_read_adc'],check=True,capture_output=True,text=True,timeout=3)
        values=pmic_values(s.stdout)
        if not values or 'VDD_CORE' not in values:
            raise ValueError('Paired current and voltage readings for the core are missing.')
        return values
    read()
    return 'pmic_paired_rails','vcgencmd pmic_read_adc',read

def integrate(samples,left,right,max_gap=0.8):
    """Integrate only a covered interval, interpolating measured boundary powers."""
    times=[x[0] for x in samples]
    lo=bisect.bisect_right(times,left)-1
    hi=bisect.bisect_left(times,right)
    if lo<0 or hi>=len(samples) or hi<=lo or right<=left:
        raise ValueError('Örnekler ölçüm aralığını kapsamıyor.')
    sel=samples[lo:hi+1]
    if len(sel)<4 or any(b[0]-a[0]>max_gap or b[0]<=a[0] for a,b in zip(sel,sel[1:])):
        raise ValueError('Güç örnekleri arasında boşluk var.')
    energy=0.
    for (a,pa),(b,pb) in zip(sel,sel[1:]):
        beg,end=max(a,left),min(b,right)
        if end<=beg:
            continue
        p0=pa+(pb-pa)*(beg-a)/(b-a)
        p1=pa+(pb-pa)*(end-a)/(b-a)
        energy+=(end-beg)*(p0+p1)/2
    return energy

def measure(engine, inputs, path, raw_file, idle_s=6):
    try:
        scope,label,sample=sensor(path)
        names=sorted(sample())
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        return dict(available=False,reason=str(exc))
    records=[]
    failures=[]
    stop=threading.Event()
    def poll():
        while not stop.is_set():
            begin=time.monotonic()
            try:
                channels=sample()
                end=time.monotonic()
                if sorted(channels)!=names or not all(math.isfinite(v) and v>=0 for v in channels.values()):
                    raise ValueError('Eksik veya geçersiz güç kanalı.')
                records.append(((begin+end)/2,channels))
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                failures.append(str(exc))
            stop.wait(max(.005,.2-(time.monotonic()-begin)))
    sampler=threading.Thread(target=poll,daemon=True)
    sampler.start()
    try:
        time.sleep(.7)
        a=time.monotonic()
        time.sleep(idle_s)
        b=time.monotonic()
        for raw in inputs:
            engine.infer(raw)
        c=time.monotonic()
        time.sleep(idle_s)
        d=time.monotonic()
        time.sleep(.7)
    finally:
        stop.set()
        sampler.join(timeout=5)
    with raw_file.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['monotonic_s','phase',*[k+'_W' for k in names]])
        for t,values in records:
            phase='load' if b<=t<=c else 'idle' if a<=t<b or c<t<=d else 'boundary'
            out.writerow([t,phase,*[values[k] for k in names]])
    result=dict(available=False,scope=scope,sensor=label,channels=names,
                samples=len(records),read_errors=len(failures),requests=len(inputs),
                monotonic_bounds_s=[a,b,c,d],energy_definition='integral of measured power over block / completed capacity estimates')
    total=[(t,sum(v.values())) for t,v in records]
    try:
        joule=integrate(total,b,c)
        idle=(integrate(total,a,b)+integrate(total,c,d))/((b-a)+(d-c))
        result.update(available=True,gross_J_per_estimate=joule/len(inputs),idle_W=idle,
                      above_idle_J_per_estimate=(joule-idle*(c-b))/len(inputs),seconds=c-b)
    except ValueError as exc:
        result['reason']=str(exc)
    return result
