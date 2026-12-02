import ctypes
import os
import struct
import sys
from pathlib import Path
import numpy as np
import torch
from executorch.runtime import Runtime
from executorch.extension.pybindings.portable_lib import _unsafe_reset_threadpool, _threadpool_get_thread_count

HERE=Path(__file__).resolve().parent
ds,nt,mode=sys.argv[1],int(sys.argv[2]),sys.argv[3]
torch.set_num_threads(nt)
_unsafe_reset_threadpool(nt)
assert _threadpool_get_thread_count()==nt and len(os.sched_getaffinity(0))==nt
fp=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib=ctypes.CDLL(str(HERE/'libbatteryio.so'))
lib.battery_open.argtypes=[ctypes.c_char_p];lib.battery_open.restype=ctypes.c_void_p
lib.battery_close.argtypes=[ctypes.c_void_p];lib.battery_close.restype=None
lib.battery_embed.argtypes=[ctypes.c_void_p,fp,fp];lib.battery_embed.restype=None
lib.battery_finish.argtypes=[ctypes.c_void_p,fp,ctypes.c_float,dp];lib.battery_finish.restype=None
base=Path(os.environ['BATTERY_PI_RUNTIME'])
paths={'fixed':base/(ds+'.head'),'calibrated':HERE/(ds+'_et_calibrated.head')}
labels=['fixed','calibrated'] if mode=='both' else [mode]
heads={k:lib.battery_open(os.fsencode(paths[k])) for k in labels}
runtime=Runtime.get()
assert runtime.backend_registry.is_available('XnnpackBackend')
programs=[runtime.load_program(str(Path(os.environ['BATTERY_ET_BLOCKS'])/f'block{i:02d}.pte')) for i in range(28)]
methods=[p.load_method('forward') for p in programs]
x0=np.empty((3,8,1024),dtype='f4')
states=np.empty((3,9,1024),dtype='f4')
reply=np.empty((len(labels),2),dtype='<f8')
sys.stdout.buffer.write(b'READY!!!')
sys.stdout.buffer.flush()
with torch.no_grad():
    while True:
        raw=sys.stdin.buffer.read(215*4)
        if not raw:break
        if len(raw)!=215*4:raise EOFError('partial input')
        x=np.frombuffer(raw,'<f4')
        lib.battery_embed(heads[labels[0]],x,x0)
        hidden=torch.from_numpy(x0)
        for i,method in enumerate(methods):
            hidden=method.execute([hidden])[0]
            if i==13:states[:,8]=hidden[:,7].numpy()
        states[:,:8]=hidden.numpy()
        for j,key in enumerate(labels):
            lib.battery_finish(heads[key],states,float(x[-1]),reply[j])
        sys.stdout.buffer.write(reply.tobytes())
        sys.stdout.buffer.flush()
for h in heads.values():lib.battery_close(h)
