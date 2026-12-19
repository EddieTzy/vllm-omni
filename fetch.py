import concurrent.futures,hashlib,json,time,urllib.request,wave
from pathlib import Path
plan=json.loads(Path('plan.json').read_text())
def fetch(item):
    k=item['id']
    p=Path(f'{k}.wav')
    for trial in range(4):
        try:
            if not p.exists():
                u=f'https://datasets-server.huggingface.co/rows?dataset=tencent%2FWildSpeech-Bench&config=default&split=train&offset={k}&length=1'
                r=json.load(urllib.request.urlopen(u,timeout=25))['rows'][0]
                url=r['row']['audio'][0]['src']
                assert plan['revision'] in url and r['row_idx']==k
                b=urllib.request.urlopen(url,timeout=35).read()
                assert b.startswith(b'RIFF')
                p.write_bytes(b)
            with wave.open(str(p)) as f: duration=f.getnframes()/f.getframerate()
            return dict(id=k,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),seconds=duration)
        except Exception as e:
            print(k,type(e).__name__,str(e)[:70],flush=True)
            time.sleep(trial+1)
    raise ValueError(k)
with concurrent.futures.ThreadPoolExecutor(5) as workers:
    rows=list(workers.map(fetch,plan['rows']))
Path('inputs.json').write_text(json.dumps(rows,indent=2))
