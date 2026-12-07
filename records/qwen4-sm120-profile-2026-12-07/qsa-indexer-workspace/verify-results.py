import json
import re
from pathlib import Path

root=Path(__file__).parent
def startup(arm):
    text=(root/f'{arm}-capacity.txt').read_text()
    kv=float(re.search(r'Available KV cache memory: ([\d.]+)',text).group(1))
    tokens=int(re.search(r'GPU KV cache size: ([\d,]+)',text).group(1).replace(',',''))
    return {'available_gib':kv, 'kv_tokens':tokens}
a,b=(startup(k) for k in ['amem','bmem'])
out=[json.loads((root/(arm+'-outputs.json')).read_text()) for arm in ('amem','bmem')]
assert [x[0] for x in out[0]] == [x[0] for x in out[1]]
print(json.dumps(dict(stock=a,candidate=b,kv_token_change=b['kv_tokens']-a['kv_tokens'],
                      kv_token_change_pct=100*(b['kv_tokens']/a['kv_tokens']-1),
                      exact_greedy_text=sum(x==y for x,y in zip(*out)),outputs=len(out[0])),indent=2))
