import json
import sys
from pathlib import Path

import numpy as np

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1])

raw=[sorted(json.loads(line),key=lambda r:r['layer']) for line in Path('routes.jsonl').read_text().splitlines()]
assert len(raw)==24
ids=np.array([[row['ids'] for row in step] for step in raw])
assert ids.shape==(24,40,16,8) and ids.min()>=0 and ids.max()<256
assert (np.diff(np.sort(ids,axis=-1),axis=-1)!=0).all()
assert all([r['layer'] for r in batch]==list(range(40)) for batch in raw)
np.savez_compressed('decode-routes.npz',experts=ids.transpose(2,0,1,3).astype('uint8'))
counts=np.array([[np.bincount(x.ravel(), minlength=256) for x in layer] for layer in ids])
active=(counts>0).sum(-1)
align=np.array([[r['align'] for r in step] for step in raw])
padded=((counts+align[:,:,None]-1)//align[:,:,None]*align[:,:,None]).sum(-1)
cap=np.array([[r['capacity'] for r in step] for step in raw])
print('route geometry: active experts p0/10/50/90/100',np.percentile(active,[0,10,50,90,100]),'alignment',np.unique(align),'reserved rows',np.unique(cap),'rounded rows median',np.median(padded),'median useful fraction',np.median(128/padded))
print('singleton share of expert assignments',(counts==1).sum()/counts.sum())
for key in ['fc1_us','fc2_us']:
    us=np.array([[r[key] for r in step] for step in raw])
    assert np.isfinite(us).all() and us.min()>0
    print(key,'median',np.median(us),'corr(active,time)',corr(active.ravel(),us.ravel()),'within-step demeaned corr',corr((active-active.mean(1,keepdims=True)).ravel(),(us-us.mean(1,keepdims=True)).ravel()))
    for x in np.array_split(np.argsort(active.ravel(),kind='stable'),4):
        print('quartile mean experts, median us',round(active.ravel()[x].mean(),1),round(np.median(us.ravel()[x]),2))
