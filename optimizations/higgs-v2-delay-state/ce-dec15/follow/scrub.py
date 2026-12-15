import gzip,json
raw=json.load(gzip.open('higgs.json.gz'))
events=[]
for e in raw['traceEvents']:
 if e.get('cat') in (None,'Trace'):continue
 k={a:b for a,b in e.items() if a in ('ph','cat','name','pid','tid','ts','dur','id','bp','s')}
 if 'args' in e:
  k['args']={a:b for a,b in e['args'].items() if a in ('correlation','External id','stream','grid','block','bytes','device','context','registers per thread','shared memory','occupancy','est. achieved occupancy %','queued','deviceType','Ev Idx')}
 events.append(k)
buf=json.dumps({'traceEvents':events,'displayTimeUnit':raw['displayTimeUnit']},separators=(',',':')).encode()
for word in [b'/data/',b'/home/',b'/workspace/',b'computeinstance-',b'/usr/']:assert word not in buf,word
with gzip.open('higgs-perfetto.json.gz','wb') as f:f.write(buf)
