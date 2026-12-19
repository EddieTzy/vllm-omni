import gzip,collections,json,statistics as s
ev=json.load(gzip.open('c8.json.gz'))['traceEvents']
for cat in ['kernel','gpu_memcpy','cuda_runtime','cpu_op']:
    c=collections.Counter(); d=collections.Counter()
    for x in ev:
        if x.get('cat')==cat:
            k=x['name']
            c[k]+=1; d[k]+=x.get('dur',0)
    print(cat,'us',round(sum(d.values()),2))
    for k,v in d.most_common(8):print(c[k],round(v,1),k[:75])
print('sizes',collections.Counter((x['name'],x['args'].get('bytes')) for x in ev if x.get('cat')=='gpu_memcpy').most_common(8))
