from pathlib import Path
from statistics import median,mean
from collections import defaultdict
import csv
data=defaultdict(list)
for f in sorted(Path(__file__).parent.glob("run?.csv")):
    for n,k,r,t,u,e in csv.reader(f.open()):
        data[int(n),int(k),int(r),t].append((float(u),float(e)))
print("N,K,rows,format,median_us,relative_L2")
for key,v in sorted(data.items()):
    assert len(v)==5 and len(set(a[1] for a in v))==1
    print(*key,median(x[0] for x in v),v[0][1],sep=',')
for r in [1,6]:
    for t in ['Q8_0','MXFP8','MXFP4']:
        a=[(median(x[0] for x in v),v[0][1]) for (n,k,rr,tt),v in data.items() if (rr,tt)==(r,t)]
        print('sum','-',r,t,round(sum(x[0] for x in a),3),round(mean(x[1] for x in a),6),sep=',')
