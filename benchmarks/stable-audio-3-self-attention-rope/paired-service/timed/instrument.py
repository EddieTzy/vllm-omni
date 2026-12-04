
# Isolated C1 diagnostic service only. No changes to either arm's forward bodies.
import importlib.util as _ilu
import json as _js
import time as _tm
from pathlib import Path as _Path
from vllm_omni.diffusion.models.stable_audio_3 import stable_audio_3_transformer as _dit
_dir = _Path('/work/sa3-rope-paired')
_spec = _ilu.spec_from_file_location('_paired_candidate', _dir / 'candidate.py')
_alt = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_alt)
_classes = (_dit.Attention, _dit.TransformerBlock, _dit.ContinuousTransformer)
_versions = [[c.forward for c in _classes], [getattr(_alt, c.__name__).forward for c in _classes]]
_pipeline = StableAudio3Pipeline.forward
def _paired_pipeline(self, *args, **kwargs):
    tag, arm = (_dir / 'selected').read_text().split()
    af, bf, df = _versions[int(arm)]
    _dit.Attention.forward = af
    _dit.TransformerBlock.forward = bf
    events = []
    def timed(module, *a, **kw):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        output = df(module, *a, **kw)
        end.record()
        events.append((start, end))
        return output
    _dit.ContinuousTransformer.forward = timed
    start = _tm.perf_counter()
    result = _pipeline(self, *args, **kwargs)
    torch.cuda.synchronize()
    wall = _tm.perf_counter() - start
    with (_dir / 'stages.jsonl').open('a') as stream:
        print(_js.dumps(dict(tag=tag,arm=int(arm),pipeline=wall,dit=sum(x.elapsed_time(y) for x,y in events)/1000,steps=len(events))), file=stream)
    return result
StableAudio3Pipeline.forward = _paired_pipeline
