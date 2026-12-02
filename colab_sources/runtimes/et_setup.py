"""An isolated ExecuTorch environment keeps the two timed native engines unchanged."""
from bootstrap import W,O,save,run
import sys,shutil,subprocess,json,urllib.request,importlib.metadata as meta
from packaging.requirements import Requirement
from packaging.version import Version
def main():
    env=W/'et-venv';py=env/'bin/python'
    run([sys.executable,'-m','venv','--without-pip','--system-site-packages',env])
    pip=[sys.executable,'-m','pip','--python',str(py),'--disable-pip-version-check','install','--no-cache-dir']
    version='1.6.0'
    info=json.load(urllib.request.urlopen('https://pypi.org/pypi/executorch/'+version+'/json',timeout=30))['info']
    reqs=[Requirement(s) for s in (info['requires_dist'] or [])]
    torch_req=next(r for r in reqs if r.name=='torch' and (r.marker is None or r.marker.evaluate()))
    installed=meta.version('torch');save(O/'et_environment_plan.json',dict(source='official PyPI and PyTorch CPU wheels',python=sys.version,system_torch=installed,executorch=version,torch_requirement=str(torch_req),available_disk=shutil.disk_usage(W).free))
    if not torch_req.specifier.contains(installed,prereleases=True):
        run([*pip,'--index-url','https://download.pytorch.org/whl/cpu',str(torch_req)])
    run([*pip,'executorch=='+version])
    output=subprocess.check_output([py,'-c','import torch,importlib.metadata as m;from executorch.runtime import Runtime;from executorch.exir import to_edge_transform_and_lower;from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner;print(torch.__version__,m.version("executorch"))'],text=True)
    save(O/'et_environment.json',dict(versions=output.strip(),env=str(py)))
if __name__=='__main__':main()
