import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import threading
import time
import wave

import requests

ROOT = Path("/work")
URL = "http://127.0.0.1:18785/v1/audio/generate"
PROMPTS = ["A marimba plays a quiet melody", "Rain pattering on a wooden roof",
           "An electric bass plays syncopated notes", "Wind and distant ocean surf"]

def measure(case, duration, steps, concurrency, pair, arm):
    (ROOT / "sa3-arm").write_text(arm)
    barrier = threading.Barrier(concurrency)
    def request(index):
        prompt = PROMPTS[(index + pair) % len(PROMPTS)]
        seed = 213 + pair * 4 + index
        body = dict(model="/work/sa3-base", input=prompt, audio_length=duration,
                    num_inference_steps=steps, guidance_scale=7., seed=seed)
        barrier.wait()
        start = time.monotonic()
        response = requests.post(URL, json=body, timeout=900)
        end = time.monotonic()
        response.raise_for_status()
        audio = response.content
        with wave.open(io.BytesIO(audio)) as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (2, 44100, 44100 * duration)
        return dict(index=index, seed=seed, start=start, end=end, latency=end-start,
                    sha256=hashlib.sha256(audio).hexdigest())
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        rows = list(pool.map(request, range(concurrency)))
    wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    return dict(case=case, seconds=duration, steps=steps, concurrency=concurrency,
                pair=pair, arm=arm, wall=wall, rows=rows)

for case,duration,steps,c in [("short_steps",6,8,1),("long_clip",60,50,1),("four_clients",6,50,4)]:
    for arm in ("baseline","candidate"):
        measure(case,duration,3,c,20,arm)
    for pair in range(4):
        order = ("baseline","candidate") if pair % 2 == 0 else ("candidate","baseline")
        for arm in order:
            print(json.dumps(measure(case,duration,steps,c,pair,arm)),flush=True)
