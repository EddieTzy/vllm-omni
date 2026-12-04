import json as _json
import time as _time
from pathlib import Path as _Path
_d = _Path('/work/sa3-scale-backlog')
_fwd = StableAudio3Pipeline.forward
def _observed(self, req):
    tic = _time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    result = _fwd(self,req)
    end = _time.monotonic()
    with (_d/'calls.jsonl').open('a') as f:
        print(_json.dumps(dict(start=tic,end=end,n=len(req.prompts),allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())), file=f)
    return result
StableAudio3Pipeline.forward = _observed
