"""Run the original AArch64 engine with an application-private glibc on Bookworm."""
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import device

PACKAGE = 'libc6-arm64-cross_2.39-0ubuntu8cross1_all.deb'
PACKAGE_BYTES = 1_197_434
PACKAGE_SHA256 = '76547cb8a4d7f057e23dcade45a17fc0f3d5c2fa0d3ff125bca56f7c4ecd7a07'
POOL_PATH = '/pool/main/c/cross-toolchain-base/' + PACKAGE
MIRRORS = ('https://archive.ubuntu.com/ubuntu', 'https://mirrors.kernel.org/ubuntu',
           'https://ftp.osuosl.org/pub/ubuntu')
LOADER = 'ld-linux-aarch64.so.1'
REQUIRED_FILES = {LOADER, 'libc.so.6', 'libm.so.6'}

def verify_package(data):
    if len(data) != PACKAGE_BYTES or hashlib.sha256(data).hexdigest() != PACKAGE_SHA256:
        raise ValueError('ARM64 glibc paketinin boyutu veya SHA-256 değeri Ubuntu kaydıyla uyuşmuyor.')
    return data

def get_package():
    with ZipFile(device.BUNDLE) as bundle:
        name = 'vendor/' + PACKAGE
        if name in bundle.namelist():
            return verify_package(bundle.read(name))
    for folder in (device.BUNDLE.parent, Path.home() / 'Downloads'):
        path = folder / PACKAGE
        if path.is_file():
            return verify_package(path.read_bytes())
    errors = []
    for mirror in MIRRORS:
        try:
            request = urllib.request.Request(mirror + POOL_PATH, headers={'User-Agent': 'Pi5-Batarya/1'})
            with urllib.request.urlopen(request, timeout=15) as response:
                return verify_package(response.read(PACKAGE_BYTES + 1))
        except (OSError, ValueError) as error:
            errors.append(f'{mirror}: {error}')
    raise RuntimeError('Ubuntu ARM64 çalışma kütüphaneleri indirilemedi.\n' + '\n'.join(errors))

def system_version():
    value = os.confstr('CS_GNU_LIBC_VERSION') or ''
    version = re.fullmatch(r'glibc (\d+)\.(\d+)(?:\.\d+)?', value)
    if version is None:
        raise RuntimeError('Kartın glibc sürümü okunamadı: ' + value)
    return value.removeprefix('glibc '), tuple(map(int, version.groups()))

def private_dir():
    record = device.read(device.ROOT / 'app-glibc.json')
    if record['package_sha256'] != PACKAGE_SHA256 or not REQUIRED_FILES.issubset(record['libraries']):
        raise ValueError('Deneye ait glibc kurulum kaydı uyuşmuyor.')
    folder = Path(record['libdir'])
    if device.ROOT.resolve() not in folder.resolve().parents:
        raise ValueError('Deneye ait glibc klasörü proje dışında.')
    for name, digest in record['libraries'].items():
        if Path(name).name != name or device.sha_file(folder / name) != digest:
            raise ValueError('Deneye ait kütüphane doğrulanamadı: ' + name)
    return folder

def status():
    version, numbers = system_version()
    needs_package = numbers < (2, 38)
    if needs_package:
        try:
            private_dir()
        except (FileNotFoundError, ValueError, KeyError, OSError):
            return dict(system_glibc=version, needs_package=True, ready=False)
    return dict(system_glibc=version, needs_package=needs_package, ready=True)

def install_package(data):
    import fcntl
    device.require_pi()
    verify_package(data)
    device.ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (device.ROOT / 'app-glibc.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if status()['ready']:
            return status()
        stage = Path(tempfile.mkdtemp(prefix='app-glibc-', dir=device.ROOT))
        try:
            deb = stage / PACKAGE
            deb.write_bytes(data)
            extracted = stage / 'package'
            subprocess.run(['dpkg-deb', '--extract', str(deb), str(extracted)], check=True)
            folder = extracted / 'usr' / 'aarch64-linux-gnu' / 'lib'
            libraries = {p.name: device.sha_file(p) for p in sorted(folder.glob('*.so*')) if p.is_file()}
            if not REQUIRED_FILES.issubset(libraries):
                raise ValueError('Resmî pakette gerekli ARM64 kütüphanesi bulunamadı.')
            info = subprocess.run([str(folder / LOADER), '--version'], check=True, capture_output=True, text=True)
            if not re.search(r'(?<!\d)2\.39(?!\d)', info.stdout.splitlines()[0]):
                raise ValueError('Paketin dinamik yükleyicisi beklenen sürümü bildirmedi.')
            device.save(device.ROOT / 'app-glibc.json',
                        dict(package=PACKAGE, package_sha256=PACKAGE_SHA256, libdir=str(folder), libraries=libraries))
        except BaseException:
            shutil.rmtree(stage)
            raise
    return status()

def launch(base):
    version, numbers = system_version()
    executable = str(base / 'battery-llama')
    env = os.environ.copy()
    if numbers >= (2, 38):
        previous = env.get('LD_LIBRARY_PATH')
        env['LD_LIBRARY_PATH'] = str(base / 'lib') + (os.pathsep + previous if previous else '')
        return [executable], env, dict(system_glibc=version, runtime='system')
    folder = private_dir()
    search_path = ':'.join(map(str, (folder, base / 'lib', '/lib/aarch64-linux-gnu', '/usr/lib/aarch64-linux-gnu')))
    prefix = [str(folder / LOADER), '--inhibit-cache', '--library-path', search_path]
    return prefix + [executable], env, dict(system_glibc=version, runtime='private', private_glibc='2.39',
                                            package_sha256=PACKAGE_SHA256, folder=str(folder))

def dependency_check(base):
    cmd, env, info = launch(base)
    if info['runtime'] == 'private':
        # Keep system utilities and Python on the board's default glibc.
        listed = subprocess.run(cmd[:-1] + ['--list', cmd[-1]], env=env, capture_output=True, text=True)
        if listed.returncode:
            raise RuntimeError('ARM64 bağımlılık denetimi başarısız:\n' + listed.stderr.strip())
        for library in ('libc.so.6', 'libm.so.6', 'libllama.so.1', 'libggml.so.1', 'libggml-base.so.1', 'libggml-cpu.so.1'):
            match = re.search(r'^[ \t]*' + re.escape(library) + r'[ \t]+=>[ \t]+(.+?)[ \t]+\(0x[0-9a-fA-F]+\)[ \t]*$',
                              listed.stdout, re.MULTILINE)
            expected = Path(info['folder']) if library in ('libc.so.6','libm.so.6') else base / 'lib'
            if not match or Path(match[1]).resolve() != (expected / library).resolve():
                raise RuntimeError('ARM64 yükleyicisi beklenen kütüphaneyi seçmedi: ' + library)
        info['loader_report'] = listed.stdout.strip().splitlines()
    return info
