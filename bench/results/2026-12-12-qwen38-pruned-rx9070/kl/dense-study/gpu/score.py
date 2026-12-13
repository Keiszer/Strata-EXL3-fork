from pathlib import Path
import csv,sys
import numpy as np
K=Path("bench/results/2026-12-12-qwen38-pruned-rx9070/kl")
D=Path(__file__).resolve().parent
def lp(x):
 x=x.astype(np.float64)
 x-=x.max(-1,keepdims=True)
 return x-np.log(np.exp(x).sum(-1,keepdims=True))
def load(f):
 assert np.fromfile(f,"<i4",count=2).tolist()==[248320,96]
 return np.memmap(f,mode="r",dtype="<f4",offset=8,shape=(96,248320))
writer=csv.writer(sys.stdout,lineterminator="\n")
writer.writerow(["sample","config","kld_pruned","kld_deployed_to_variant","top1_pruned","identical_to_deployed"])
for name in ["creative1","code1","math1","science1","prose1"]:
 ref=load(K/"control"/(name+".bf16"))
 base=load(K/"logits"/(name+".target"))
 for label in ["deployed","dense","basic","unpack"]:
  f=D/label/(name+".target")
  if label!="deployed" and (not f.exists() or f.stat().st_size!=95354888):continue
  x=base if label=="deployed" else load(f)
  a=b=c=0
  for i in range(0,96,8):
   p,q,r=(lp(z[i:i+8]) for z in [ref,base,x])
   a+=(np.exp(p)*(p-r)).sum()
   b+=(np.exp(q)*(q-r)).sum()
   c+=(p.argmax(1)==r.argmax(1)).sum()
  writer.writerow([name,label,a/96,b/96,c,np.array_equal(x,base)])
