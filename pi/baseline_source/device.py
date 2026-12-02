"""Scientific inputs, device identity and deployment of the frozen AArch64 archive."""
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ARCHIVE_URL = 'https://drive.google.com/file/d/1xb9vxqGJkAjiT48vTx2LTZVP1wNyitif/view'
ARCHIVE_NAME = 'ARM64_Qwen_Batarya.tar'
WIRE_BYTES = 215 * 4
BUNDLE = Path(sys.argv[0]).resolve()
ROOT = Path.home() / 'qwen_pi5_batarya'
MIB = 1 << 20

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4*MIB), b''):
            h.update(part)
    return h.hexdigest()

def save(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.write('\n')
    os.replace(tmp.name, path)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def payload():
    with zipfile.ZipFile(BUNDLE) as z:
        meta = json.loads(z.read('data/lock.json'))
        content = {}
        for name, digest in meta['payload_sha256'].items():
            raw = z.read('data/' + name)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError('Girdi özeti uyuşmuyor: ' + name)
            content[name] = raw
    panels = {}
    for ds, expected in meta['datasets'].items():
        raw = content[ds+'.f32']
        rows = list(csv.DictReader(io.StringIO(content[ds+'.csv'].decode('utf8'))))
        if len(raw)!=expected['records']*WIRE_BYTES or len(rows)!=expected['records']:
            raise ValueError('Eksik test verisi: ' + ds)
        selected = [i for i,r in enumerate(rows) if r['arm_soc'] and r['arm_soh']]
        if selected!=expected['panel_indices'] or len({rows[i]['cell'] for i in selected})!=expected['cells']:
            raise ValueError('Hücre kimlikleri uyuşmuyor: ' + ds)
        panels[ds] = rows, raw
    return meta, panels

def device_model():
    try:
        return Path('/proc/device-tree/model').read_bytes().rstrip(b'\0').decode('utf8')
    except OSError:
        return ''

def require_pi():
    if 'Raspberry Pi 5' not in device_model() or platform.machine().lower() not in {'aarch64','arm64'}:
        raise RuntimeError('Bu ölçüm fiziksel Raspberry Pi 5 ve 64 bit Linux gerektirir.')

def identity():
    import time
    return dict(board=device_model(), host=socket.gethostname(), machine=platform.machine(),
                kernel=platform.release(), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                os_release=Path('/etc/os-release').read_text().strip(),
                affinity=sorted(os.sched_getaffinity(0)), clock='CLOCK_MONOTONIC',
                time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))

def probe():
    require_pi()
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    sizes = {str(p): shutil.disk_usage(p).free for p in [ROOT,Path('/dev/shm')] if p.is_dir()}
    return dict(**identity(), free_bytes=sizes)

def platform_readings():
    def read_optional(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None
    result = {k:read_optional(p) for k,p in {
        'temp_mC':'/sys/class/thermal/thermal_zone0/temp',
        'cpu0_kHz':'/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq',
        'governor':'/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'}.items()}
    if shutil.which('vcgencmd'):
        try:
            out=subprocess.run(['vcgencmd','get_throttled'],capture_output=True,text=True,timeout=5)
            result['throttled']=out.stdout.strip() if out.returncode==0 else None
        except (OSError,subprocess.TimeoutExpired):
            result['throttled']=None
    return result

def verify_runtime(base, model, meta):
    required = {'battery-llama':meta['binary'], **{ds+'.head':h for ds,h in meta['head'].items()}}
    for fn,h in required.items():
        if sha_file(base/fn)!=h:
            raise ValueError('Dağıtım dosyası değişmiş: ' + fn)
    if model.stat().st_size!=meta['gguf_bytes'] or sha_file(model)!=meta['gguf']:
        raise ValueError('GGUF ağırlıklarının özeti uyuşmuyor.')
    for ds in meta['datasets']:
        if (base/(ds+'_four.f32')).stat().st_size!=4*WIRE_BYTES:
            raise ValueError('Geliştirme girdisi eksik: '+ds)

def deployment(meta, verify=True):
    config = read(ROOT/'deployment.json')
    base = Path(config['runtime'])
    model = Path(config['model'])
    if config['sha256'] != meta['archive_sha'] or not model.exists():
        raise FileNotFoundError('Model yeniden kurulmalı.')
    if verify:
        verify_runtime(base,model,meta)
    return base, model

class DigestReader:
    def __init__(self, stream):
        self.stream, self.count, self.hash = stream, 0, hashlib.sha256()
    def read(self,n=-1):
        b=self.stream.read(n)
        self.count+=len(b)
        self.hash.update(b)
        return b

def install(stream, meta):
    require_pi()
    ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
    if shutil.disk_usage(ROOT).free < 64*MIB:
        raise OSError('Uygulama ve günlükler için en az 64 MiB boş disk gerekiyor.')
    in_ram = shutil.disk_usage(ROOT).free < meta['archive_bytes']+300*MIB
    if in_ram:
        mem_kib = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
        if not Path('/dev/shm').is_dir() or shutil.disk_usage('/dev/shm').free < meta['gguf_bytes']+64*MIB or mem_kib*1024 < meta['gguf_bytes']+1200*MIB:
            raise OSError('Model için boş disk veya /dev/shm alanı yetersiz.')
    base=Path(tempfile.mkdtemp(prefix='runtime-',dir=ROOT))
    model_dir=Path(tempfile.mkdtemp(prefix='pi5-qwen-',dir='/dev/shm')) if in_ram else base
    model=model_dir/'battery-qwen-q8.gguf'
    hashed=DigestReader(stream)
    try:
        links=[]
        with tarfile.open(fileobj=hashed,mode='r|*') as archive:
            for member in archive:
                mp=PurePosixPath(member.name)
                if mp.is_absolute() or '..' in mp.parts or not mp.parts or mp.parts[0]!='ARM64_Qwen_Batarya':
                    raise ValueError('Arşiv yolu tanınmıyor.')
                dest=base.joinpath(*mp.parts[1:])
                if member.isdir():
                    dest.mkdir(parents=True,exist_ok=True)
                elif member.issym() and dest.parent==base/'lib' and PurePosixPath(member.linkname).name==member.linkname and member.linkname not in ('','.','..'):
                    links.append((dest,member.linkname))
                elif member.isfile():
                    if dest==base/'battery-qwen-q8.gguf':
                        dest=model
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(member) as fd, dest.open('xb') as out:
                        shutil.copyfileobj(fd,out,4*MIB)
                    dest.chmod(0o700 if dest.name=='battery-llama' or dest.suffix=='.sh' else 0o600)
                else:
                    raise ValueError('Desteklenmeyen arşiv üyesi: '+member.name)
        while hashed.read(4*MIB):
            pass
        if hashed.count!=meta['archive_bytes'] or hashed.hash.hexdigest()!=meta['archive_sha']:
            raise ValueError('Aktarılan ARM64 arşivinin SHA-256 değeri uyuşmuyor.')
        for path,target in links:
            path.symlink_to(target)
        verify_runtime(base,model,meta)
        save(ROOT/'deployment.json',dict(runtime=str(base),model=str(model),sha256=meta['archive_sha']))
    except BaseException:
        shutil.rmtree(base)
        if model_dir!=base:
            shutil.rmtree(model_dir)
        raise
    return dict(runtime=str(base),model=str(model),model_in_ram=in_ram,verified=True)
