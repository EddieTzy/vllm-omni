"""Run from the evidence directory with Python 3.10+."""
from pathlib import Path
import hashlib,json,statistics,wave,csv,zipfile,collections
def rows(p):return list(map(json.loads,Path(p).read_text().splitlines()))
def read(p):return json.loads(Path(p).read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
quality={r["sha"]:r for r in rows("fixed/quality.log")}
corpus=read("fixed/corpus.json")["rows"]
for tag in ("base","bf","native"):
    requests=rows(f"fixed/{tag}/requests.jsonl")
    for phase,n in (("C1",64),("C8",128)):
        group=[r for r in requests if r["phase"]==phase]
        assert len(group)==n
        with zipfile.ZipFile(f"audio/{tag}-{phase}.zip") as packed:
            for r in group:
                pcm=packed.read(r["file"])
                assert sha(pcm)==r["sha256"] and quality[r["sha256"]]["samples"]*2==len(pcm)
                assert len(pcm)==round(48000*r["audio"]) and r["id"]==corpus[r["i"]]["id"]
                offset=0
                for t,size in r["arrivals"]:
                    chunk=pcm[offset:offset+size]
                    assert len(chunk)==size
                    offset+=size
                assert offset==len(pcm)
                wav=Path('audio',tag+'-'+r['file'].replace('.pcm','.wav'))
                if wav.exists():
                    with wave.open(str(wav)) as w:
                        assert (w.getframerate(),w.getsampwidth(),w.getnchannels())==(24000,2,1)
                        assert w.readframes(w.getnframes())==pcm
        print(tag,phase,n,'verified')
for name in ['engine','bf16']:
    layers=read('profiles/'+name+'-layers.json')['Layers']
    print(name,'MHA',sum('mha' in str(layer).lower() for layer in layers))
for name in ['replay','bf16-replay','native']:
    print(name,collections.Counter((r['label'],r['finite']) for r in rows('profiles/'+name+'.jsonl')))
print('max abs QK',max(max(r['qk_abs_max'].values()) for r in read('profiles/qk-ranges.json')))
errors=read('profiles/native-errors.json')
for name in ('bf16','native'):
    vals=[r['rel'] for r in errors if r['engine']==name]
    print(name,len(vals),statistics.mean(vals))
sustained=list(csv.DictReader(open('sustained/summary.csv')))
for c in ('1','8','16'):
    a,b=[statistics.mean(float(r['throughput']) for r in sustained if r['concurrency']==c and r['engine']==tag) for tag in ['base','bf']]
    print(c,a,b,b/a-1)
