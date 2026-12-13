import sys, json, torch,numpy as np
from pathlib import Path
sys.path.insert(0,'../../../tools')
import dflash2_mxfp4 as mx
from safetensors import safe_open
torch.set_num_threads(4)
root=Path('../../../../models/qwen38-flash-next-coder-pruned-bf16')
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
rng=np.random.default_rng(42)
for i,key in enumerate(['0.linear_attn.in_proj_z','0.linear_attn.out_proj','0.linear_attn.in_proj_qkv','3.self_attn.q_proj','0.mlp.shared_expert.down_proj','3.self_attn.k_proj']):
 key='model.language_model.layers.'+key+'.weight'
 with safe_open(root/index[key],framework='pt') as f:w=f.get_tensor(key).float().numpy()
 n,k=w.shape
 x=rng.standard_normal((6,k),dtype=np.float32)
 y=x@w.T
 a=w.reshape(-1,32)
 peak=a[np.arange(len(a)),abs(a).argmax(1)].reshape(-1,1)
 d=np.abs(peak)/127
 v=a*(1.0/np.where(d==0,1,d))
 q=np.copysign(np.floor(abs(v)+0.5),v).astype("i1")
 q8=np.concatenate([d.astype('<f2').view('u1'),q.view('u1')],axis=1)
 codes,s4=mx.pack(w)
 b4,e=mx.encode(a)
 r4=np.ldexp(mx.MAG[b4&7]*np.where(b4<8,1.,-1.).astype('f'),e[:,None].astype(int)-127)
 b=torch.from_numpy(a)
 e8=torch.ceil(torch.log2(b.abs().amax(1,keepdim=True).clamp_min(1e-25)/448))
 f8=(b/torch.exp2(e8)).to(torch.float8_e4m3fn)
 r8=(f8.float()*torch.exp2(e8)).numpy()
 qf=f8.view(torch.uint8).numpy().reshape(-1,16,k//32,2,2,8).transpose(0,2,4,1,3,5).copy()
 sf=(e8.numpy()+127).astype('u1').reshape(-1,16,k//32).transpose(0,2,1).copy()
 print(i,key,n,k,'weight rel L2 Q8_0 MX8 MX4',*[round(float(np.linalg.norm(a-r)/np.linalg.norm(a)),6) for r in [q*d.astype('f2').astype('f'),r8,r4]],flush=True)
 with open(str(i)+'.bin','wb') as h:
  for t in [np.array([n,k],dtype='i4'),x,y,q8,qf,sf,codes,s4]:t.tofile(h)
