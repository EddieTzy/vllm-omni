import csv
from pathlib import Path
import numpy as np
runs=[list(map(int,line.split())) for line in Path('counters.log').read_text().splitlines() if line.split() and line.split()[0].isdigit()]
units,*rows=list(csv.DictReader(open('counters-raw.csv')))
assert units['dram__bytes_op_read.sum']=='Mbyte' and len(runs)==len(rows)==18
out=[]
for (n,k,step,layer,active),r in zip(runs,rows):
    read=float(r['dram__bytes_op_read.sum'])
    weights=active*n*k/1e6
    out.append([n,step,layer,active,read,weights,100*(read-weights)/read])
for n in [1024,2048]:
    a=np.array([r for r in out if r[0]==n])
    print(n,'experts',a[:,3].tolist(),'non-compulsory-weight upper bound % min/median/max',np.percentile(a[:,-1],[0,50,100]),'MB/extra expert fitted slope, intercept',np.polyfit(a[:,3],a[:,4],1))
with open('summary.csv','w') as f:
    w=csv.writer(f);w.writerow(['N','step','layer','active','DRAM_read_MB','once_weight_MB','remaining_pct']);w.writerows(out)
