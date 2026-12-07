import json
import random
import sys
import time
from pathlib import Path
from vllm import LLM, SamplingParams

def main():
    arm=sys.argv[1]
    work=Path('/work')
    llm=LLM(model='/weights',trust_remote_code=True,max_model_len=4096,max_num_seqs=8,
            max_num_batched_tokens=16384,enable_prefix_caching=False,gpu_memory_utilization=.85,
            profiler_config=dict(profiler='torch',torch_profiler_dir=str(work/'traces'/arm),torch_profiler_with_stack=False))
    params=SamplingParams(temperature=0,max_tokens=1,logprobs=5)
    for name,lengths in [('c1-512',[512]),('c1-2048',[2048]),('c8-2048',[2048]*8),('mixed',[128,256,383,512,769,1024,1536,2048]),('edge',[2047,2048]),('fallback',[2049])]:
        rng=random.Random(991)
        prompts=[dict(prompt_token_ids=[rng.randrange(1000,30000) for _ in range(n)]) for n in lengths]
        for rep in range(7):
            start=time.monotonic()
            rows=llm.generate(prompts,params,use_tqdm=False)
            elapsed=time.monotonic()-start
            tokens=[r.outputs[0].token_ids[0] for r in rows]
            tops=[{k:v.logprob for k,v in r.outputs[0].logprobs[0].items()} for r in rows]
            with (work/(arm+'.jsonl')).open('a') as f:
                print(json.dumps(dict(name=name,rep=rep,elapsed=elapsed,tokens=tokens,tops=tops)),file=f)
        if name=='c8-2048' and arm.endswith('1'):
            llm.start_profile(profile_prefix=arm)
            llm.generate(prompts,params,use_tqdm=False)
            llm.stop_profile()

    if arm.endswith("2"):
        prompts=[
            "用两句话解释为什么冬天能看到呼出的白气。",
            "Translate to English: 小船在天亮之前离开了港口。",
            "Review this Python function and explain its behavior:\ndef f(xs):\n    return list(dict.fromkeys(xs))",
            "A shop sells 12 boxes with 8 pencils each and gives away 17 pencils. How many remain? Show the calculation.",
            "Explain the difference between prefill and decode in transformer inference.",
            ("第一个仓库位于杭州，储存茶叶。第二个仓库位于广州，储存大米。\n"*15)+"广州的仓库储存什么？",
            ("The log records delivery of 17 crates at noon and 3 at night.\n"*70)+"Summarize the quantities in the log.",
            ("def add(a, b):\n    return a + b\n\n"*50)+"Write a unit test for add.",
        ]
        texts=llm.get_tokenizer()
        requests=[dict(prompt_token_ids=texts.encode(p)) for p in prompts]
        result=llm.generate(requests,SamplingParams(temperature=0,max_tokens=8,ignore_eos=True),use_tqdm=False)
        with (work/(arm+'-text.json')).open('w') as f:
            json.dump([dict(prompt=p,n=len(req['prompt_token_ids']),tokens=res.outputs[0].token_ids,text=res.outputs[0].text) for p,req,res in zip(prompts,requests,result)],f,ensure_ascii=False)

if __name__=='__main__': main()
