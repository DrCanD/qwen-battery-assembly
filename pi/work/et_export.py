"""Export the original block graph using the bit-exact GGUF copy of the Q8 weights."""
import ast
import csv
import gc
import hashlib
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.runtime import Runtime
import gguf

WORK=Path(__file__).resolve().parent
DATA=WORK/'inputs/et'
BLOCKS=WORK/'et_blocks'
SRC=WORK.parents[1]/'colab_sources/runtimes/et_run.py'
T=8
node=ast.parse(SRC.read_text(encoding='utf8'))
node.body=[x for x in node.body if isinstance(x,ast.ClassDef) and x.name=='Block']
exec(compile(node,str(SRC),'exec'))


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
    torch.set_num_threads(2)
    path=DATA/'battery-qwen-q8.gguf'
    assert sha(path)=='302d667e892b66fba517ae32c83ba7fae584dc7b0decf193883ef3aeda0205a0'
    reader=gguf.GGUFReader(path)
    tensors={t.name:t for t in reader.tensors}
    scalar=lambda k:reader.get_field('qwen3.'+k).contents()
    params=tuple(scalar(s) for s in ['attention.head_count','attention.head_count_kv','attention.key_length','attention.layer_norm_rms_epsilon','rope.freq_base'])
    params=tuple(int(p) if j<3 else float(p) for j,p in enumerate(params))
    assert int(scalar('block_count'))==28
    fields=dict(attn_norm='attn_norm',qnorm='attn_q_norm',knorm='attn_k_norm',post='ffn_norm',q='attn_q',k='attn_k',v='attn_v',o='attn_output',gate='ffn_gate',up='ffn_up',down='ffn_down')
    def weight(name):
        tt=tensors[name+'.weight']
        if tt.tensor_type==gguf.GGMLQuantizationType.F32:return np.array(tt.data,dtype=np.float32,copy=True)
        assert tt.tensor_type==gguf.GGMLQuantizationType.Q8_0
        raw=tt.data.view('u1').reshape(tt.data.shape[0],-1,34)
        scales=raw[:,:,:2].copy().view('<f2').astype('<f4')
        return np.ascontiguousarray((raw[:,:,2:].view('i1')*scales).reshape(raw.shape[0],-1))
    BLOCKS.mkdir(exist_ok=True)
    gen=torch.Generator().manual_seed(261129)
    check=torch.randn(3,8,1024,generator=gen)
    ref=list(csv.DictReader((DATA/'et_export.csv').open()))
    out=[]
    for i in range(28):
        m=Block({k:weight(f'blk.{i}.'+v) for k,v in fields.items()},params,weight('output_norm') if i==27 else None).eval()
        p=BLOCKS/f'block{i:02d}.pte'
        exported=torch.export.export(m,(check,))
        graph=to_edge_transform_and_lower(exported,partitioner=[XnnpackPartitioner()])
        binary=graph.to_executorch()
        delegates=[str(a.id) for a in binary.executorch_program.execution_plan[0].delegates]
        assert delegates==ref[i]['delegates'].split(',')
        temp=p.with_suffix('.part')
        with temp.open('wb') as f:binary.write_to_file(f)
        temp.replace(p)
        del graph,binary,exported
        prog=Runtime.get().load_program(str(p));method=prog.load_method('forward')
        with torch.no_grad():
            et=method.execute([check])[0].clone()
            expected=m(check)
            diff=float((et-expected).abs().max())
            cos=float(torch.nn.functional.cosine_similarity(et.flatten(),expected.flatten(),dim=0))
        assert cos>.9999
        actual=sha(p)
        out.append(dict(layer=i,bytes=p.stat().st_size,sha256=actual,colab_sha256=ref[i]['sha'],matches_colab_bytes=actual==ref[i]['sha'],eager_max_abs=diff,eager_cosine=cos,delegates=','.join(delegates)))
        with (BLOCKS/'export_check.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
        print(i+1,28,p.stat().st_size,actual==ref[i]['sha'],cos,flush=True)
        check=et.contiguous()
        del m,method,prog,expected,et
        gc.collect()

if __name__=='__main__':
    main()
