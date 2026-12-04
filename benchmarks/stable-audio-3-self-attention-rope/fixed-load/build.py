from pathlib import Path
import sys

root = Path.cwd()
out = root/'sa3-rope-load'
arm,boot = sys.argv[1:]
source = (root/'sa3-rope-final'/f'{arm}.py').read_text()
needle = '        batch, _, device = *x.shape[:2], x.device'
assert source.count(needle)==1
source=source.replace(needle,needle+'''
        key = tuple(x.shape[:2])
        if key not in _observed_rope_shapes:
            _observed_rope_shapes.add(key)
            print("ROPE_DIT_SHAPE", key, flush=True)
''')+'\n_observed_rope_shapes = set()\n'
(out/f'transformer-{boot}.py').write_text(source)
path='vllm_omni/diffusion/models/stable_audio_3/pipeline_stable_audio_3.py'
source=(root/'sa3-pr-audio'/path).read_text()
source += '''
import time as _clock
from pathlib import Path as _Path
import json as _json
from vllm_omni.diffusion.models.stable_audio_3 import stable_audio_3_transformer as _dit
_pipeline_forward = StableAudio3Pipeline.forward
def _load_forward(self, req, *args, **kwargs):
    entry = _clock.monotonic()
    target = _Path("/work/sa3-rope-load/profile-BOOT")
    if target.is_file():
        target.unlink()
        original = _dit.ContinuousTransformer.forward
        def capture(module, *a, **kw):
            _dit.ContinuousTransformer.forward = original
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                y = original(module,*a,**kw)
                torch.cuda.synchronize()
            prof.export_chrome_trace("/work/sa3-rope-load/dit-BOOT.json.gz")
            return y
        _dit.ContinuousTransformer.forward = capture
    result = _pipeline_forward(self, req, *args, **kwargs)
    print("ROPE_PIPELINE", _json.dumps([entry, _clock.monotonic(), len(req.prompts)]), flush=True)
    return result
StableAudio3Pipeline.forward = _load_forward
'''.replace('BOOT',boot)
(out/f'pipeline-{boot}.py').write_text(source)
