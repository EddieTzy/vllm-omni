import json
import random
from pathlib import Path

import numpy as np
from vllm import LLM, SamplingParams

def main():
    llm = LLM(model='/weights',trust_remote_code=True,max_model_len=512,max_num_seqs=8,
              max_num_batched_tokens=4096,enable_prefix_caching=True,gpu_memory_utilization=0.8,
              enable_return_routed_experts=True)
    rng = random.Random(35)
    prompts = [dict(prompt_token_ids=[rng.randrange(1000,30000) for _ in range(64)]) for _ in range(8)]
    responses = llm.generate(prompts,SamplingParams(temperature=0,max_tokens=17,ignore_eos=True),use_tqdm=False)
    data = np.stack([r.outputs[0].routed_experts for r in responses])
    print("routing shape",data.shape,flush=True)
    assert data.shape[0]==8 and data.shape[1] in (80,81) and data.shape[2:]==(40,8),data.shape
    data=data[:,64:80]
    assert data.min()>=0 and data.max()<256
    np.savez_compressed('/work/decode-routes.npz',experts=data.astype('uint8'))
    counts=np.stack([np.bincount(data[:,t,l,:].reshape(-1),minlength=256) for t in range(16) for l in range(40)])
    print('active/step/layer',np.percentile((counts>0).sum(1),[0,10,50,90,100]),'assignments in singleton experts',int((counts==1).sum()),'assignments',int(counts.sum()),flush=True)
if __name__=='__main__':main()
