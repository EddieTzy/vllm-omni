import hashlib
import json
import statistics
import wave
from pathlib import Path

root = Path(__file__).parent
rows = json.loads((root / "results.json").read_text())
assert len(rows) == 32
assert [r["arm"] for r in rows] == ["base"] * 8 + ["native"] * 16 + ["base"] * 8
assert [r["boot"] for r in rows] == [i // 8 for i in range(32)]
print("| Output / steps | Main mean → PR (ms) | Reduction | Mean RTF | P50 ms | Max ms | WAV + PCM matches |")
print("|---|---:|---:|---:|---:|---:|---:|")
for d, n in [(6,8), (6,50), (30,100)]:
    groups = [[r for r in rows if r["phase"] == "bench" and r["arm"] == arm and (r["d"],r["n"]) == (d,n)] for arm in ("base", "native")]
    for group in groups:
        assert [r["seed"] for r in group] == [42,43,44,45]
        for r in group:
            path = root / "wav" / f"{r['arm']}-{d}s-{n}steps-{r['seed']}.wav"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r["wav"]
            with wave.open(str(path)) as w:
                assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (44100, 2, 44100*d)
                pcm = w.readframes(w.getnframes())
                assert any(pcm) and hashlib.sha256(pcm).hexdigest() == r["pcm"]
    a,b = [[r["t"] for r in group] for group in groups]
    x,y = map(statistics.mean,(a,b))
    match = sum(all(v[k]==w[k] for k in ("wav","pcm")) for v,w in zip(*groups))
    print(f"| {d}s / {n} | {x*1000:.1f} → {y*1000:.1f} | {100*(1-y/x):.1f}% | {x/d:.4f} → {y/d:.4f} | {statistics.median(a)*1000:.1f} → {statistics.median(b)*1000:.1f} | {max(a)*1000:.1f} → {max(b)*1000:.1f} | {match}/4 |")
