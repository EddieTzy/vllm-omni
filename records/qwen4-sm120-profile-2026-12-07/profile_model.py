import inspect
import json
import random
import time
from pathlib import Path

from vllm import LLM, SamplingParams, __version__


def main():
    work = Path("/work")
    traces = work / "traces"
    traces.mkdir(exist_ok=True)
    print("vLLM", __version__, flush=True)
    llm = LLM(model="/work/weights", trust_remote_code=True,
              max_model_len=3072, max_num_seqs=8, max_num_batched_tokens=16384,
              enable_prefix_caching=False, gpu_memory_utilization=0.85,
              profiler_config=dict(profiler="torch", torch_profiler_dir=str(traces),
                                   torch_profiler_with_stack=False))
    rng = random.Random(35)
    for label, batch, input_n, output_n in (
        ("prefill_c1",1,2048,1), ("prefill_c8",8,2048,1),
        ("decode_c1",1,64,64), ("decode_c8",8,64,64),
    ):
        prompts = [dict(prompt_token_ids=[rng.randrange(1000,30000) for _ in range(input_n)]) for _ in range(batch)]
        params = SamplingParams(temperature=0,max_tokens=output_n,ignore_eos=True)
        def run(p):
            start = time.perf_counter()
            results = llm.generate(prompts,p,use_tqdm=False)
            assert len(results)==batch and all(len(r.outputs[0].token_ids)==p.max_tokens for r in results)
            return time.perf_counter()-start
        run(params)
        times=[run(params) for _ in range(3)]
        # Keep decode captures short. A decode trace also includes the first prefill.
        short = SamplingParams(temperature=0,max_tokens=min(8,output_n),ignore_eos=True)
        before=set(traces.rglob("*.json*"))
        if "profile_prefix" in inspect.signature(llm.start_profile).parameters:
            llm.start_profile(profile_prefix=label)
        else:
            llm.start_profile()
        run(short)
        llm.stop_profile()
        after=set(traces.rglob("*.json*"))
        row=dict(label=label,batch=batch,input_n=input_n,output_n=output_n,seconds=times,
                 traces=[str(f.relative_to(work)) for f in sorted(after-before)])
        with (work/"measurements.jsonl").open("a") as f:
            print(json.dumps(row),file=f)
        print(row,flush=True)


if __name__=="__main__":
    main()
