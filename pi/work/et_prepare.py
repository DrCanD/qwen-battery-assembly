from pathlib import Path
import ast
import hashlib
import json
import zipfile
import pandas as pd

WORK=Path(__file__).resolve().parent
OLD=WORK.parents[1]/'colab_sources/assembly'
folder=WORK.parents[1]/'colab_sources/runtimes'
dst=WORK/'et_deploy'
dst.mkdir(exist_ok=True)
src=(folder/'battery_llama.cpp').read_text(encoding='utf8').split('struct Capture{')[0]
src=src.replace('#include "llama.h"','').replace('#include "ggml-backend.h"','')
ft=next(n for n in ast.parse((folder/'et_bench.py').read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='compile_io')
tail=next(n.value.value for n in ft.body if isinstance(n,ast.AugAssign) and n.target.id=='s')
(dst/'edge_io.cpp').write_text(src+tail,encoding='utf8')
with zipfile.ZipFile(WORK.parent/'battery_pi.zip') as f:
    lock=json.loads(f.read('data/lock.json'))
cal=json.loads((WORK/'et_calib_lock.json').read_text())
heads={}
for ds in ['KIT','XJTU']:
    h=WORK/'inputs/et'/(ds+'_et_calibrated.head')
    assert hashlib.sha256(h.read_bytes()).hexdigest()==cal[ds]['sha']
    heads[ds]=dict(fixed=lock['head'][ds],calibrated=cal[ds]['sha'])
    df=pd.read_csv(WORK/'inputs/et'/(ds+'_et_predictions.csv.gz'))
    df.to_csv(dst/(ds+'_et_reference.csv'),index=False)
(dst/'et_heads.json').write_text(json.dumps(heads))
