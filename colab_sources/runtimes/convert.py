"""Repack ASML blocks losslessly as GGUF and extract frozen coefficients from ELF."""
from bootstrap import W, O, OLD, R, sha, save
import sys, struct, shutil
import numpy as np
sys.path.insert(0,str(R/'gguf-py'))
import gguf

def model():
    base=np.memmap(W/'qwen_q8.asmbin',mode='r',dtype=np.uint8)
    u=lambda pos:struct.unpack_from('<I',base,pos)[0]
    u64=lambda pos:struct.unpack_from('<Q',base,pos)[0]
    f=lambda pos:struct.unpack_from('<f',base,pos)[0]
    assert bytes(base[:4])==b'ASML' and u(4)==2 and len(base)==u64(104)
    d,ff,layers,nh,nkv,hd,vocab,ctx=[u(k) for k in range(8,40,4)]
    dest=W/'battery-qwen-q8.gguf'
    wr=gguf.GGUFWriter(dest,'qwen3',use_temp_file=True)
    for key,val in {'name':'Qwen3-0.6B battery encoder','vocab_size':vocab,'context_length':ctx,'embedding_length':d,'feed_forward_length':ff,'block_count':layers,
        'head_count':nh,'head_count_kv':nkv,'key_length':hd,'value_length':hd,'rope_dimension_count':hd,'rope_freq_base':f(44),
        'layer_norm_rms_eps':f(40),'tokenizer_model':'none','file_type':7,'quantization_version':2}.items():
        getattr(wr,'add_'+key)(val)
    info=[]
    def vec(name,pos,n):
        a=base[pos:pos+4*n].view('<f4')
        wr.add_tensor(name+'.weight',a);info.append((name,(n,),pos,'F32'))
        return pos+a.nbytes
    def mat(name,pos,rows,cols):
        pos=(pos+63)//64*64;nb=cols//32;stride=nb*34
        a=base[pos:pos+rows*stride].reshape(rows,stride)
        b=np.empty((rows,nb,34),dtype='u1')
        b[:,:,0:2]=a[:,cols:].reshape(rows,nb,2)
        b[:,:,2:34]=a[:,:cols].reshape(rows,nb,32)
        assert np.array_equal(b[:,:,:2].reshape(rows,-1),a[:,cols:]) and np.array_equal(b[:,:,2:].reshape(rows,-1),a[:,:cols])
        wr.add_tensor(name+'.weight',b.reshape(rows,stride),raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        info.append((name,(rows,cols),pos,'Q8_0'));return pos+a.nbytes
    mat('token_embd',u64(72),vocab,d)
    for i in range(layers):
        off=u64(80)+i*u64(88); prefix='blk.'+str(i)+'.'
        for name,n in [('attn_norm',d),('attn_q_norm',hd),('attn_k_norm',hd),('ffn_norm',d)]:off=vec(prefix+name,off,n)
        for name,rows,cols in [('attn_q',nh*hd,d),('attn_k',nkv*hd,d),('attn_v',nkv*hd,d),('attn_output',d,nh*hd),('ffn_gate',ff,d),('ffn_up',ff,d),('ffn_down',d,ff)]:
            off=mat(prefix+name,off,rows,cols)
        assert (off+63)//64*64==u64(80)+(i+1)*u64(88)
    vec('output_norm',u64(96),d)
    wr.write_header_to_file();wr.write_kv_data_to_file();wr.write_tensors_to_file();wr.close()
    # Validate the stored result independently, including every int8 and binary16 scale.
    reader=gguf.GGUFReader(dest); stored={x.name:x for x in reader.tensors}
    for name,shape,pos,dt in info:
        t=stored[name+'.weight']
        if dt=='F32':
            assert np.array_equal(t.data.view(np.uint8).ravel(),base[pos:pos+shape[0]*4])
        else:
            rows,cols=shape;blocks=cols//32
            b=t.data.view('u1').reshape(rows,blocks,34)
            a=base[pos:pos+rows*blocks*34].reshape(rows,-1)
            assert np.array_equal(a[:,cols:],b[:,:,:2].reshape(rows,-1)) and np.array_equal(a[:,:cols],b[:,:,2:].reshape(rows,-1))
    save(O/'gguf_audit.json',dict(tensors=len(info),q8=sum(s[-1]=='Q8_0' for s in info),f32=sum(s[-1]=='F32' for s in info),bytewise_passed=True,gguf_sha256=sha(dest),bytes=dest.stat().st_size,source_sha256=sha(W/'qwen_q8.asmbin'),embedding_input='numeric; tied complete embedding matrix retained'))
    return dest

def coefficients(ds):
    elf=(W/('battery-states-'+ds.lower()+'.elf')).read_bytes()
    dims=[34,34,32,26,38,42,8]
    signature=struct.pack('<7I',*dims);anchor=elf.find(signature)
    assert anchor>=32768 and elf.find(signature,anchor+1)<0
    align=lambda n:(n+31)//32*32
    start=align(anchor+28);nominal={'XJTU':2.,'KIT':3.}[ds]
    def layout(n):
        off=start; spans=[]
        def eat(count,size):
            nonlocal off
            off=align(off);spans.append((off,count*size));off+=count*size
        for k in range(3):
            for dim in dims:eat(dim*1024,4)
            for j in range(3):eat(1024*144,4)
            for j in range(3):eat(432,8)
            eat(max(1,n*432),8);eat(max(1,n),8)
        eat(3,8);eat(3,8);eat(3,4);eat(1,8)
        return spans
    for n in range(1100):
        data=layout(n);p=data[-2][0];q=data[-1][0]
        if q+8>len(elf):break
        if struct.unpack_from('<3I',elf,p)==(n,n,n) and struct.unpack_from('<d',elf,q)[0]==nominal:break
    else:raise ValueError('could not locate readout')
    assert q+8<=len(elf) and struct.unpack_from('<d',elf,q)[0]==nominal and struct.unpack_from('<3I',elf,p)==(n,n,n)
    dst=W/(ds+'.head')
    with dst.open('wb') as f:
        f.write(struct.pack('<8s7IId',b'BATHEAD1',*dims,n,nominal))
        f.write(elf[anchor-32768:anchor])
        for p,length in data[:-2]:f.write(elf[p:p+length])
    return dict(path=dst.name,centers=n,nominal=nominal,sha256=sha(dst),source_elf=sha(W/('battery-states-'+ds.lower()+'.elf')))
if __name__=='__main__':
    save(O/'readout_audit.json',{ds:coefficients(ds) for ds in ['KIT','XJTU']})
    model()
