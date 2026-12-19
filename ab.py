import hashlib,json,time,torch
from pathlib import Path
from vllm import SamplingParams
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.model_extras.multimodal_chat import build_multimodal_prompt
from vllm_omni.outputs.utils import audio_to_waveform
from vllm_omni.metrics.definitions import resolve_audio_sample_rate

import asyncio,sys
async def main():
    root=Path('/data')
    rows=json.loads(Path('plan.json').read_text())['rows']
    model=AsyncOmni(model='/data/model',deploy_config='/tmp/single.yaml',init_timeout=1000,stage_init_timeout=800,log_stats=True)
    async def run(row,c,sem):
        async with sem:
                i=row['i']
                mode=label
                seed=row['seed']
                rid=f"{mode}-c{c}-i{i}"
                p=build_multimodal_prompt('qwen2_5_omni','use_audio',audio_path=f"/tmp/{row['id']}.wav",question='')
                greedy=SamplingParams(temperature=0.0,top_k=-1,max_tokens=2048,seed=seed,repetition_penalty=1.1)
                talk=SamplingParams(temperature=0.9,top_p=0.8,top_k=40,max_tokens=4096,seed=seed,repetition_penalty=1.05,stop_token_ids=[8294])
                print('BEGIN',i,mode,flush=True)
                start=time.perf_counter()
                rec=dict(task=rid,i=i,id=row['id'],mode=mode,seed=seed)
                async for o in model.generate(p,request_id=rid,sampling_params_list=[greedy,talk,greedy.clone()]):
                    if o.final_output_type=='audio':
                        x=audio_to_waveform(o.multimodal_output['audio']).detach().cpu().float().contiguous()
                        dt=time.perf_counter()-start
                        rate=int(resolve_audio_sample_rate(o.multimodal_output))
                        assert x.numel() and x.isfinite().all() and x.abs().max()>0
                        Path('/result/'+rid+'.f32').write_bytes(x.numpy().tobytes())
                        rec.update(dt=dt,rate=rate,seconds=x.numel()/rate,pcm=hashlib.sha256(x.numpy().tobytes()).hexdigest())
                    else:
                        rec.update(text_dt=time.perf_counter()-start,text=''.join(item.text for item in o.outputs))
                assert 'pcm' in rec
                print('E2EROW',json.dumps(rec),flush=True)
                return rec
    try:
        for arm in "AB":
            label="warm"+arm
            Path("/tmp/arm").write_text(arm)
            await run(rows[0],0,asyncio.Semaphore(1))
        for rep,arm in enumerate('ABBA'):
            c=8
            label=f'{arm}{rep}'
            Path('/tmp/arm').write_text(arm)
            sem=asyncio.Semaphore(c)
            start=time.perf_counter()
            group=rows[1:17] if rep<2 else rows[17:33]
            results=await asyncio.gather(*(run(row,c,sem) for row in group))
            elapsed=time.perf_counter()-start
            print('SCORE',label,c,elapsed,sum(r['seconds'] for r in results)/elapsed,flush=True)
    finally:model.shutdown()
if __name__=='__main__':asyncio.run(main())
