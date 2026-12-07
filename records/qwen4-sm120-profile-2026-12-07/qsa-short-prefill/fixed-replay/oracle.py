import json
from pathlib import Path
from vllm import LLM,SamplingParams
def main():
    p=Path('/work')
    data={r['id']:r for r in json.loads((p/'dataset.json').read_text())}
    llm=LLM(model='/weights',trust_remote_code=True,max_model_len=4096,max_num_seqs=8,max_num_batched_tokens=16384,enable_prefix_caching=False,gpu_memory_utilization=.85,seed=35)
    for k in json.loads((p/'oracle-ids.json').read_text()):
        (p/'oracle-item').write_text(k)
        llm.generate([data[k]['prompt']], SamplingParams(temperature=0,max_tokens=1),use_tqdm=False)
if __name__=='__main__':main()
