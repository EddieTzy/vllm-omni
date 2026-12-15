import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import threading
import time
import urllib.request

p = argparse.ArgumentParser()
p.add_argument('--tag', required=True)
p.add_argument('--seconds', type=int, default=120)
p.add_argument('--reverse', action='store_true')
args = p.parse_args()
root = Path(__file__).resolve().parent
out = root/args.tag
out.mkdir(exist_ok=True)
rows = json.loads((root.parent/'fixed/corpus.json').read_text())['rows']
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
model = json.load(opener.open('http://127.0.0.1:8091/v1/models', timeout=10))['data'][0]['id']
payloads = []
for r in rows:
    payloads.append(json.dumps(dict(model=model, input=r['input'], ref_text=r['ref_text'],
        ref_audio='data:audio/wav;base64,'+base64.b64encode((root.parent/'fixed/refs'/r['ref_file']).read_bytes()).decode(),
        response_format='pcm', stream=True, stream_format='audio', seed=123)).encode())
lock = threading.Lock()
dest = (out/'requests.jsonl').open('a', buffering=1)

def request(i, phase, seq, save=False):
    start = time.monotonic()
    rec = dict(tag=args.tag, phase=phase, i=i, seq=seq, id=rows[i]['id'],
               language=rows[i]['language'], start=start, utc=time.time())
    try:
        req = urllib.request.Request('http://127.0.0.1:8091/v1/audio/speech',
            payloads[i], {'Content-Type':'application/json'})
        chunks, arrivals = [], []
        with opener.open(req, timeout=180) as resp:
            while True:
                b = resp.read1(65536)
                if not b:
                    break
                arrivals.append([time.monotonic()-start, len(b)])
                chunks.append(b)
        end = time.monotonic()
        pcm = b''.join(chunks)
        if not pcm or len(pcm)%2:
            raise ValueError('empty or odd-size PCM')
        first = arrivals[0][0]
        elapsed, gap = 0, 0
        for t, size in arrivals:
            gap = max(gap, t-first-elapsed)
            elapsed += size/48000
        rec.update(first=first, total=end-start, end=end, audio=len(pcm)/48000,
                   arrivals=arrivals, gap=gap, sha256=hashlib.sha256(pcm).hexdigest())
        if save:
            name = f'{phase}-{seq:06d}-{i}.pcm'
            (out/name).write_bytes(pcm)
            rec['file'] = name
    except Exception as exc:
        rec.update(error=repr(exc), total=time.monotonic()-start, end=time.monotonic())
    with lock:
        dest.write(json.dumps(rec)+'\n')
    return rec

# Prewarm every reference on both arms so cache misses are not coupled to concurrency order.
for i in range(len(rows)):
    r = request(i, 'warm', i)
    if 'error' in r:
        raise RuntimeError(r)
print('WARM_COMPLETE', args.tag, flush=True)
for c in ([16,8,1] if args.reverse else [1,8,16]):
    phase = 'C'+str(c)
    for i in range(min(c, 8)):
        r = request(i, 'settle'+phase, i)
        if 'error' in r:
            raise RuntimeError(r)
    counter = 0
    order = list(range(len(rows)))
    random.Random(11375+c).shuffle(order)
    begin = time.monotonic()
    deadline = begin+args.seconds
    (out/'phase.json').write_text(json.dumps(dict(phase=phase, start=begin, deadline=deadline)))
    print('BEGIN', args.tag, phase, flush=True)
    def worker():
        global counter
        while True:
            with lock:
                if time.monotonic() >= deadline:
                    return
                seq = counter
                counter += 1
            i = order[seq%len(order)]
            request(i, phase, seq, save=(phase=='C1' and seq<len(rows)) or seq<8)
    with ThreadPoolExecutor(c) as pool:
        list(pool.map(lambda _: worker(), range(c)))
    finish = time.monotonic()
    summary = dict(tag=args.tag, phase=phase, start=begin, stop_issuing=deadline,
                   end=finish, seconds=finish-begin, requests=counter)
    with (out/'batches.jsonl').open('a') as f:
        f.write(json.dumps(summary)+'\n')
    print('FINISH', json.dumps(summary), flush=True)
    (out/'phase.json').write_text(json.dumps(dict(phase='idle', start=finish)))
dest.close()
