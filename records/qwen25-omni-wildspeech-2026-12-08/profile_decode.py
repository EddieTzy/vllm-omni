"""Profile one already-warm DiT evaluation in each mode on one saved request."""
from pathlib import Path
import json, torch, os
source=Path('/study/default.py').read_text()
source=source.replace("rows=json.loads(Path('/study/manifest.json').read_text())","rows=json.loads(Path('/study/manifest.json').read_text())[1:2]")
source=source.replace("dit.forward=replay if enabled else original",'''impl=replay if enabled else original
            forward_step=0
            def measured(**kwargs):
                global forward_step
                forward_step+=1
                if forward_step!=3:
                    return impl(**kwargs)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    out=impl(**kwargs)
                    torch.cuda.synchronize()
                prof.export_chrome_trace('/study/dit-'+('graph' if enabled else 'eager')+'.json.gz')
                return out
            dit.forward=measured''')
source=source.replace("with open('paired.jsonl'","with open('profile-only.jsonl'")
exec(compile(source,'bench-profile','exec'))
