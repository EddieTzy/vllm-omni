from pathlib import Path
import json
from vllm import LLM, SamplingParams
def main():
    work=Path('/work')
    llm=LLM(model='/weights',trust_remote_code=True,max_model_len=4096,max_num_seqs=8,max_num_batched_tokens=16384,enable_prefix_caching=False,gpu_memory_utilization=.85,seed=35,async_scheduling=False)
    tokenizer=llm.get_tokenizer()
    options={tokenizer.encode(' '+l,add_special_tokens=False)[0]:l for l in 'ABCD'}
    assert len(options)==4
    params=SamplingParams(max_tokens=1,temperature=0,allowed_token_ids=list(options),logprobs=4,logprob_token_ids=list(options))
    lookup={r['id']:r for r in json.loads((work/'holdout.json').read_text())}
    data=[lookup[k] for k in json.loads((work/'eligible-ids.json').read_text())]
    for size in (8,):
        test=data
        for j in range(0,len(test),size):
            batch=test[j:j+size]
            for rep,arm in enumerate('ABBA' if j//size%2==0 else 'BAAB'):
                tag=f'{size}-{j}-{rep}-{arm}'
                (work/'mode.txt').write_text(tag)
                outputs=llm.generate([r['prompt'] for r in batch],params,use_tqdm=False)
                with (work/'rows.jsonl').open('a') as f:
                    for r,out in zip(batch,outputs,strict=True):
                        y=out.outputs[0]
                        scores={options[k]:v.logprob for k,v in y.logprobs[0].items() if k in options}
                        assert set(scores)==set('ABCD')
                        print(json.dumps(dict(tag=tag,size=size,id=r['id'],answer=r['answer'],pred=options[y.token_ids[0]],n=len(out.prompt_token_ids),scores=scores)),file=f)
if __name__=='__main__':main()
