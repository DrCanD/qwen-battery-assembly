"""Run from Windows with python Pi5_Batarya_Olcumu.zip, or start it directly on the Pi."""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import webbrowser
import zipfile
from pathlib import Path
import pi_glibc
from device import ARCHIVE_NAME, ARCHIVE_URL, BUNDLE, ROOT, deployment, device_model, install, payload, probe, read, require_pi, save, sha_file

def emit(data):
    print(json.dumps(data,ensure_ascii=True),flush=True)

def archive_path(explicit,meta,open_browser):
    def find():
        if explicit:
            paths=[Path(explicit).expanduser()]
        else:
            folders=[BUNDLE.parent,Path.cwd(),Path.home()/'Downloads']
            paths=[p for d in dict.fromkeys(folders) if d.is_dir() for p in sorted(d.glob('ARM64_Qwen_Batarya*.tar'))]
        return next((p for p in paths if p.is_file() and p.stat().st_size==meta['archive_bytes']),None)
    src=find()
    if not src and not explicit and open_browser:
        print('Model arşivi gerekli. Açılan Drive sayfasından indirip İndirilenler klasöründe bırakın. İndirme tamamlanınca deney devam eder.\n'+ARCHIVE_URL,flush=True)
        webbrowser.open(ARCHIVE_URL)
        deadline=time.monotonic()+600
        while src is None and time.monotonic()<deadline:
            time.sleep(3)
            src=find()
    if not src:
        raise FileNotFoundError('Gerekli arşiv: '+ARCHIVE_NAME+'\n'+ARCHIVE_URL+'\nDosyanın konumu --archive ile verilebilir.')
    if sha_file(src)!=meta['archive_sha']:
        raise ValueError('Seçilen ARM64 arşivinin SHA-256 değeri doğrulanamadı: '+str(src))
    return src

def identifier(run_id):
    if not re.fullmatch(r'[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}',run_id):
        raise ValueError('Geçersiz çalışma kimliği.')
    return ROOT/'runs'/run_id

def status(run_id):
    folder=identifier(run_id)
    state=read(folder/'state.json')
    if state['status']=='running':
        pid=state.get('pid')
        cmd=Path(f'/proc/{pid}/cmdline')
        try:
            live=cmd.is_file() and run_id.encode() in cmd.read_bytes().split(b'\0')
        except OSError:
            live=False
        if not live:
            state.update(status='failed',error='The worker ended without completing (power loss, restart or operating-system termination).')
    if (folder/'progress.json').is_file():
        state['progress']=read(folder/'progress.json')['stage']
    if (folder/'preflight.json').is_file():
        state['first_prediction']=read(folder/'preflight.json')
    if (folder/'worker.log').is_file():
        with (folder/'worker.log').open('rb') as f:
            f.seek(max(0,f.seek(0,2)-1200))
            lines=f.read().decode('utf8','replace').splitlines()
        if lines: state['last']=lines[-1]
    return state

def existing(power):
    latest=ROOT/'latest.json'
    if not latest.is_file():
        return None
    previous=read(latest)
    state=status(previous['id'])
    same=previous['bundle']==sha_file(BUNDLE) and previous.get('power')==power
    if state['status']=='running' and not same:
        raise RuntimeError('Kartta farklı yapılandırmayla devam eden bir ölçüm var: '+previous['id'])
    return state if same else None

def start(power,new):
    import fcntl
    from uuid import uuid4
    require_pi()
    ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (ROOT/'launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current=existing(power)
        if current and (current['status']=='running' or (current['status']=='complete' and not new)):
            return current
        tag=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]
        folder=identifier(tag)
        folder.mkdir(parents=True,exist_ok=False)
        options=dict(id=tag,power=power,bundle=sha_file(BUNDLE))
        save(folder/'options.json',options)
        with (folder/'worker.log').open('ab') as log:
            process=subprocess.Popen([sys.executable,'-u',str(BUNDLE),'worker',tag],
                                     stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        state=dict(id=tag,status='running',pid=process.pid)
        save(folder/'state.json',state)
        save(ROOT/'latest.json',options)
        return state

def worker(tag):
    from measure import run_study
    folder=identifier(tag)
    # The launcher has published the pid before this worker writes its final state.
    for _ in range(100):
        if (folder/'state.json').is_file():
            break
        time.sleep(.05)
    try:
        result=run_study(folder,read(folder/'options.json')['power'])
        if not result['tests_complete']:
            raise RuntimeError('Testler tamamlanmadı.')
        save(folder/'state.json',dict(id=tag,status='complete',pid=os.getpid()))
    except BaseException as exc:
        traceback.print_exc()
        save(folder/'state.json',dict(id=tag,status='failed',pid=os.getpid(),error=str(exc)))
        raise

def export_results(tag):
    folder=identifier(tag)
    if status(tag)['status']=='running':
        raise RuntimeError('Koşu devam ediyor.')
    with zipfile.ZipFile(sys.stdout.buffer,'w',zipfile.ZIP_DEFLATED) as dest:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                dest.write(p,p.name)

def readiness(meta):
    try:
        deployment(meta)
        return True
    except (ValueError,KeyError,OSError):
        return False

def ssh_args(host):
    if not re.fullmatch(r'[A-Za-z0-9][@a-zA-Z0-9_.:-]*',host):
        raise ValueError('SSH hedef adı geçersiz.')
    options=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=7','-o','StrictHostKeyChecking=yes']
    return [*options,host]

def remote(ssh,args,**kw):
    return subprocess.run([*ssh,shlex.join([str(x) for x in args])],check=True,**kw)

def response(ssh,args,**kw):
    res=remote(ssh,args,stdout=subprocess.PIPE,**kw)
    return json.loads(res.stdout)

def desktop(options,meta):
    identity_program="import json,platform; from pathlib import Path; print(json.dumps([Path('/proc/device-tree/model').read_bytes().rstrip(b'\\0').decode(),platform.machine()]))"
    hosts=[options.host] if options.host else ['battery-pi']
    ssh=None
    reasons=[]
    for host in hosts:
        try:
            remote_ssh=ssh_args(host)
            model,machine=response(remote_ssh,['python3','-c',identity_program],stderr=subprocess.PIPE)
            if 'Raspberry Pi 5' not in model or machine not in ('arm64','aarch64'):
                raise RuntimeError('SSH hedefi bir 64 bit Pi 5 değil: '+str((model,machine)))
            ssh=remote_ssh
            print(f'Bağlandı: {host} | {model} | {machine}',flush=True)
            break
        except subprocess.CalledProcessError as e:
            reasons.append(host+': '+(e.stderr or b'').decode(errors='replace').strip())
    if ssh is None:
        raise RuntimeError('Pi bağlantısı kurulamadı.\n'+'\n'.join(reasons))
    bundle_sha=sha_file(BUNDLE)
    remote_name='qwen_pi5_batarya/bin/'+bundle_sha+'.zip'
    upload=("import hashlib,os,sys,tempfile; from pathlib import Path; "
            "p=Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True,mode=0o700); "
            "b=sys.stdin.buffer.read(); assert hashlib.sha256(b).hexdigest()==sys.argv[2]; "
            "f=tempfile.NamedTemporaryFile(dir=p.parent,delete=False); f.write(b); f.close(); "
            "os.replace(f.name,p); print('ok')")
    with BUNDLE.open('rb') as f:
        remote(ssh,['python3','-c',upload,remote_name,bundle_sha],stdin=f,stdout=subprocess.PIPE)
    call=['python3','-u',remote_name]
    base_args=['--power-input-uw',options.power_input_uw] if options.power_input_uw else []
    prev=response(ssh,[*call,'previous',*base_args])
    keep=prev and (prev['status']=='running' or (prev['status']=='complete' and not options.new))
    if not keep:
        print('Kartta model ve sabit katsayılar denetleniyor.',flush=True)
        out=response(ssh,[*call,'ready'])
        abi=out['glibc']
        print('Karttaki glibc sürümü: '+abi['system_glibc'],flush=True)
        if not abi['ready']:
            print('Deney için ARM64 çalışma kütüphaneleri hazırlanıyor (1,2 MB).',flush=True)
            response(ssh,[*call,'install-glibc'],input=pi_glibc.get_package())
        if not out['ready']:
            src=archive_path(options.archive,meta,open_browser=True)
            print(f'ARM64 arşivi karta aktarılıyor ({meta["archive_bytes"]//(1<<20)} MiB).',flush=True)
            with src.open('rb') as f:
                response(ssh,[*call,'install'],stdin=f)
        state=response(ssh,[*call,'start',*base_args,*(['--new'] if options.new else [])])
    else:
        state=prev
    tag=state['id']
    outdir=BUNDLE.parent/'Pi5_Batarya_Sonuclari'
    outdir.mkdir(exist_ok=True)
    progress_file=outdir/(tag+'.progress.json')
    print('Koşu '+tag+' kartta bağımsız çalışır. Bağlantı kesilirse aynı komutla sonuçlar alınabilir.',flush=True)
    last=None
    showed_prediction=False
    while True:
        save(progress_file,dict(state,observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        first=state.get('first_prediction')
        if first and not showed_prediction:
            print(f'Kartta ilk kestirim ({first["dataset"]}): SoC %{100*first["pi_soc"]:.3f}, SoH %{100*first["pi_soh"]:.3f}.',flush=True)
            showed_prediction=True
        if state['status']!='running':
            break
        info=(state.get('progress'),state.get('last'))
        if info!=last and any(info):
            print(' | '.join(x for x in info if x),flush=True)
            last=info
        time.sleep(15)
        state=response(ssh,[*call,'status',tag])
    dest=outdir/(tag+'.zip')
    with tempfile.NamedTemporaryFile(dir=outdir,delete=False) as tmp:
        tmp_name=tmp.name
        remote(ssh,[*call,'export',tag],stdout=tmp)
    with zipfile.ZipFile(tmp_name) as z:
        if z.testzip() or json.loads(z.read('state.json'))['status']!=state['status']:
            raise RuntimeError('Aktarılan sonuç paketi doğrulanamadı.')
        if state['status']=='complete':
            s=json.loads(z.read('summary.json'))
            if s['physical'] is not True or s['tests_complete'] is not True or any(s['accuracy'][ds]['n']!=v['records'] for ds,v in meta['datasets'].items()):
                raise ValueError('Fiziksel sonuç kaydı eksik.')
    os.replace(tmp_name,dest)
    print('Sonuçlar: '+str(dest),flush=True)
    if state['status']!='complete':
        raise RuntimeError(state.get('error','Koşu tamamlanmadı.'))
    for ds,acc in s['accuracy'].items():
        print(f'{ds}: {acc["n"]} kayıt, SoC MAE {acc["soc_mae_pp"]:.3f} puan, SoH MAE {acc["soh_mae_pp"]:.3f} puan.')
    for row in s['latency']:
        print(f'{row["dataset"]}, {row["threads"]} iş parçacığı: p95 {row["p95_ms"]:.1f} ms, tepe bellek {row["peak_engine_RSS_MiB"]:.1f} MiB.')
    print('Güç ölçüm kapsamı: '+', '.join(sorted({r.get('scope','ölçülemedi') for r in s['energy']})))

def main():
    p=argparse.ArgumentParser(description='Qwen battery benchmark on a physical Raspberry Pi 5. Windows needs Python and OpenSSH. The Pi needs 64-bit Linux and Python 3.')
    p.add_argument('action',nargs='?',choices=['auto','verify','ready','install','install-glibc','previous','start','worker','status','export'],default='auto')
    p.add_argument('id',nargs='?')
    p.add_argument('--archive',help='Path to the unmodified ARM64_Qwen_Batarya.tar')
    p.add_argument('--host',help='SSH host or alias (default battery-pi)')
    p.add_argument('--new',action='store_true',help='Start a new trial when a completed one already exists')
    p.add_argument('--power-input-uw',help='Optional path on the Pi reporting microwatts from an independently verified whole-board input meter')
    args=p.parse_args()
    meta,_=payload()
    if args.action=='verify':
        emit(dict(verified=True,records=sum(x['records'] for x in meta['datasets'].values()),physical_cells=sum(x['cells'] for x in meta['datasets'].values()),datasets=meta['datasets'],archive_sha256=meta['archive_sha']))
    elif args.action=='auto':
        if device_model().startswith('Raspberry Pi 5'):
            require_pi()
            prev=existing(args.power_input_uw)
            keep=prev and (prev['status']=='running' or (prev['status']=='complete' and not args.new))
            if not keep and not pi_glibc.status()['ready']:
                pi_glibc.install_package(pi_glibc.get_package())
            if not keep and not readiness(meta):
                with archive_path(args.archive,meta,False).open('rb') as src:
                    install(src,meta)
            state=start(args.power_input_uw,args.new)
            print('Koşu: '+str(identifier(state['id']))+'\nİlerleme: '+str(identifier(state['id'])/'worker.log'))
        else:
            desktop(args,meta)
    else:
        require_pi()
        if args.action=='ready':
            emit(dict(ready=readiness(meta),board=probe(),glibc=pi_glibc.status()))
        elif args.action=='install':
            emit(install(sys.stdin.buffer,meta))
        elif args.action=='install-glibc':
            emit(pi_glibc.install_package(sys.stdin.buffer.read(pi_glibc.PACKAGE_BYTES+1)))
        elif args.action=='previous':
            emit(existing(args.power_input_uw))
        elif args.action=='start':
            if not pi_glibc.status()['ready']:
                pi_glibc.install_package(pi_glibc.get_package())
            emit(start(args.power_input_uw,args.new))
        elif args.action=='worker':
            worker(args.id)
        elif args.action=='status':
            emit(status(args.id))
        elif args.action=='export':
            export_results(args.id)

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        print(str(error),file=sys.stderr)
        sys.exit(1)
