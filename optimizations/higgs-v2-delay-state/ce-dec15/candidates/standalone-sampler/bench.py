"""Run from the PR checkout with base_talker.py from the parent revision."""
import ast
import statistics
import time
from pathlib import Path
import torch
import vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_v2_talker as talker

def sampler(source):
    method = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "_sample_audio_codes_upstream")
    method.decorator_list = []
    ns = vars(talker).copy()
    exec(compile(ast.Module(body=[method], type_ignores=[]), "sampler", "exec"), ns)
    return ns[method.name]

torch.manual_seed(42)
base = sampler(Path("base_talker.py").read_text())
head = talker.HiggsAudioV2TalkerForConditionalGeneration._sample_audio_codes_upstream
print(torch.__version__, torch.cuda.get_device_name())
for rows in (8, 32, 128, 256):
    logits = torch.randn(rows, 1026, device="cuda", dtype=torch.bfloat16)
    def draw(fn):
        return fn(logits, 1.0, 50, 0.95)
    with torch.random.fork_rng(devices=[0]):
        expected = draw(base)
        state = torch.cuda.get_rng_state()
    assert torch.equal(expected, draw(head)) and torch.equal(state, torch.cuda.get_rng_state())
    for fn in (base, head):
        for _ in range(20):
            draw(fn)
    for fn in (base, head, head, base):
        times = []
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(100):
                draw(fn)
            torch.cuda.synchronize()
            times.append(round((time.perf_counter() - start) * 1e4, 2))
        print(rows, "base" if fn is base else "head", statistics.median(times), times)
