"""Verify archived outputs and reconstruct the original client reads."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for arm in ("B", "B2", "E", "E2", "X", "X2"):
    for group in map(json.loads, (root.parent / f"{arm}.jsonl").read_text().splitlines()):
        if not group["c"]:
            continue
        for index, row in enumerate(group["rows"]):
            name = f"{group['key']}-{index}"
            path = root / arm / f"{name}.flac"
            pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-"])
            if hashlib.sha256(pcm).hexdigest() != row["sha"]:
                raise ValueError(path)
            if not name.startswith("pcm"):
                continue
            dest = Path(sys.argv[1]) / arm / name
            dest.mkdir(parents=True, exist_ok=True)
            offset = 0
            for k, (_, size) in enumerate(row["arrivals"]):
                (dest / f"{k:04d}.pcm").write_bytes(pcm[offset:offset + size])
                offset += size
            if offset != len(pcm):
                raise ValueError(path)
