"""Direct BF16 weight round trips with a common CPU BF16 forward pass."""
from pathlib import Path
import sys, torch, runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import evaluate
load=evaluate.load_model
fmt=sys.argv.pop(1)
assert fmt in ('q8','mx8','mx4')
def convert(w):
    result=torch.empty_like(w)
    for x,y in zip(w.split(1024), result.split(1024)):
        v=x.float().reshape(-1,32)
        peak=v.abs().amax(-1,True).clamp_min(1e-25)
        if fmt=='q8':
            scale=peak/127
            z=v*scale.reciprocal()
            q=(z.abs()+0.5).floor().copysign_(z)*scale.half().float()
        elif fmt=='mx8':
            scale=(peak/448).log2().ceil().exp2()
            q=(v/scale).to(torch.float8_e4m3fn).float()*scale
        else:
            base=peak.log2().floor()-2
            best=torch.full_like(peak,float('inf'))
            q=torch.zeros_like(v)
            for delta in [0,1,-1]:
                scale=(base+delta).clamp(-8,6).exp2()
                a=v.abs()/scale
                h=(a*2).round().clamp_max_(4)*0.5
                h+=(a>2.5)
                h+=(a>=3.5)
                h+=(a>5)*2
                r=h.copysign_(v)*scale
                cost=(r-v).square().sum(-1,True)
                q=torch.where(cost<best,r,q)
                best=torch.minimum(best,cost)
        assert torch.isfinite(q).all()
        y.copy_(q.view_as(y))
    return result
def patched(path):
    model,head=load(path)
    assert model.config.num_experts==256
    roles=('linear_attn.in_proj_qkv','linear_attn.in_proj_z','linear_attn.out_proj',
           'self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
           'mlp.shared_expert.gate_proj','mlp.shared_expert.up_proj','mlp.shared_expert.down_proj')
    modules=[m for name,m in model.named_modules() if name.endswith(roles)]
    assert len(modules)==300,len(modules)
    print('dense matrices',len(modules)+1,'weights',sum(m.weight.numel() for m in modules)+head.numel(),flush=True)
    for i,m in enumerate(modules):
        m.weight=torch.nn.Parameter(convert(m.weight),requires_grad=False)
        if i%60==0:print('matrix',i,flush=True)
    return model,convert(head)
evaluate.load_model=patched
runpy.run_path(str(here.parent/'control.py'),run_name='__main__')
