import sys, json, torch,numpy as np
from pathlib import Path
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
 print(i,key,n,k)
 with open(str(i)+'.bin','wb') as h:
  for t in [np.array([n,k],dtype='i4'),x,y,q8]:t.tofile(h)
