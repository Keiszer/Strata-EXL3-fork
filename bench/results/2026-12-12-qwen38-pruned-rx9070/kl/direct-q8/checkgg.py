import ctypes as c,sys,json
sys.path.insert(0,'tools')
from qwen38_dense_q8 import *
verify=c.CDLL('build-hip/df8/checkgg.so').mismatch
verify.restype=c.c_uint64
src=Path('../models/qwen38-flash-next-coder-pruned-bf16')
index=json.loads((src/'model.safetensors.index.json').read_text())['weight_map']
bad=zeros=n=0
with safe_open(sys.argv[1],framework='pt') as packed:
 for i,(name,(r,k)) in enumerate(projections()):
  mode=1 if name.endswith('in_proj_z') else 2 if name.endswith('in_proj_qkv') else 3 if name.endswith('linear_attn.out_proj') else 0
  assert k%128==0
  key=name+'.weight'
  with safe_open(src/index[key],framework='pt') as bf:
   x=bf.get_tensor(key)
   q=packed.get_tensor(PREFIX+name)
   z=c.c_uint64()
   b=verify(c.c_void_p(x.data_ptr()),c.c_void_p(q.data_ptr()),r,k,mode,c.byref(z))
   if b or z.value: print(name,b,z.value,flush=True)
   bad+=b;zeros+=z.value;n+=r*k//32
print('matrices',i+1,'blocks',n,'mismatched',bad,'zero-scale payload differences',zeros)
assert not bad
