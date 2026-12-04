import json as _json
import time as _time
_fwd = StableAudio3Pipeline.forward
def _observed(self, req):
    tic = _time.monotonic()
    result = _fwd(self, req)
    end = _time.monotonic()
    params = req.sampling_params_list if isinstance(req, DiffusionRequestBatch) else [req.sampling_params]
    with open('/work/sa3-mixed/calls.jsonl','a') as f:
        print(_json.dumps(dict(start=tic,end=end,seeds=[p.generator.initial_seed() if hasattr(p.generator, "initial_seed") else p.seed for p in params])),file=f)
    return result
StableAudio3Pipeline.forward = _observed
