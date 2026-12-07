import json, random, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams
def main():
    arm = sys.argv[1]
    base = Path('/work')
    traces = base/'traces'/arm
    traces.mkdir(parents=True,exist_ok=True)
    llm=LLM(model='/weights',trust_remote_code=True,max_model_len=3072,max_num_seqs=8,max_num_batched_tokens=16384,enable_prefix_caching=False,gpu_memory_utilization=0.85,moe_backend='triton' if arm.startswith('b') else 'auto',profiler_config=dict(profiler='torch',torch_profiler_dir=str(traces),torch_profiler_with_stack=False))
    rng=random.Random(35)
    prompts=[dict(prompt_token_ids=[rng.randrange(1000,30000) for _ in range(64)]) for _ in range(8)]
    for batch in (1,8):
        params=SamplingParams(temperature=0,max_tokens=64,ignore_eos=True)
        for rep in range(6):
            tic=time.perf_counter()
            results=llm.generate(prompts[:batch],params,use_tqdm=False)
            sec=time.perf_counter()-tic
            ids=[x.outputs[0].token_ids for x in results]
            assert len(ids)==batch and all(len(seq)==64 for seq in ids)
            with (base/(arm+'.jsonl')).open('a') as f:
                print(json.dumps(dict(batch=batch,rep=rep,seconds=sec,ids=ids)),file=f)
        if arm.endswith('1') and batch==8:
            llm.start_profile(profile_prefix=arm+'c8')
            llm.generate(prompts,SamplingParams(temperature=0,max_tokens=8,ignore_eos=True),use_tqdm=False)
            llm.stop_profile()
if __name__=='__main__':main()
