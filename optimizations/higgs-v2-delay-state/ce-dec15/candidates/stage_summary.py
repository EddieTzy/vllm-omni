"""Run from candidates/. Each drained phase uses its own completion-order slice.

Times are rounded server wall intervals. Stages overlap under async chunking.
No row-level join to client IDs or subtraction of stage times is implied.
"""
import json
import re
from pathlib import Path
from statistics import median

lines = Path("stage_times.txt").read_text().splitlines()
print("arm phase count median_total_s median_stage0_s median_stage1_s")
for arm in ("B", "E", "E2", "B2"):
    for group in map(json.loads, Path(arm + ".jsonl").read_text().splitlines()):
        n = len(group["rows"])
        phase, lines = lines[:n], lines[n:]
        values = []
        for line in phase:
            match = re.fullmatch(
                arm + r" total=([\d.]+)s preprocess=[\d.]+s engine=[\d.]+s stages=\[0:([\d.]+)s,1:([\d.]+)s\] transfers=\[0->1=[\d.]+ms\]", line
            )
            assert match, line
            values.append(tuple(map(float, match.groups())))
        assert len(values) == n
        if group["c"]:
            print(arm, group["key"], n, *(round(median(col), 3) for col in zip(*values)))
assert not lines
