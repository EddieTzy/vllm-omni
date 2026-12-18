import hashlib,json,time,torch
from pathlib import Path
from vllm import SamplingParams
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.model_extras.multimodal_chat import build_multimodal_prompt
from vllm_omni.outputs.utils import audio_to_waveform
from vllm_omni.metrics.definitions import resolve_audio_sample_rate

def main():
    root=Path('/data')
    rows=json.loads(Path('plan.json').read_text())['rows']
    model=Omni(model='/data/model',deploy_config='/tmp/single.yaml',init_timeout=1000,stage_init_timeout=800,log_stats=True)
    try:
        for row in rows:
            i=row['i']
            for mode in list(__import__('itertools').permutations(('base','triton','torchbf')))[i%6]:
                seed=row['seed']
                Path('/tmp/mode').write_text(f'{mode} {seed}')
                p=build_multimodal_prompt('qwen2_5_omni','use_audio',audio_path=f"/tmp/{row['id']}.wav",question='')
                greedy=SamplingParams(temperature=0.0,top_k=-1,max_tokens=2048,seed=seed,repetition_penalty=1.1)
                talk=SamplingParams(temperature=0.9,top_p=0.8,top_k=40,max_tokens=2048,seed=seed,repetition_penalty=1.05,stop_token_ids=[8294])
                print('BEGIN',i,mode,flush=True)
                start=time.perf_counter()
                rec=dict(task="random",i=i,id=row['id'],mode=mode,seed=seed)
                for o in model.generate([p],[greedy,talk,greedy.clone()],py_generator=True,use_tqdm=False):
                    if o.final_output_type=='audio':
                        x=audio_to_waveform(o.multimodal_output['audio']).detach().cpu().float().contiguous()
                        dt=time.perf_counter()-start
                        rate=int(resolve_audio_sample_rate(o.multimodal_output))
                        assert x.numel() and x.isfinite().all() and x.abs().max()>0
                        x.numpy().tofile(f"/result/{row['id']}-{mode}.f32")
                        rec.update(dt=dt,rate=rate,seconds=x.numel()/rate,pcm=hashlib.sha256(x.numpy().tobytes()).hexdigest())
                    else:
                        rec.update(text_dt=time.perf_counter()-start,text=''.join(item.text for item in o.outputs))
                assert 'pcm' in rec
                print('E2EROW',json.dumps(rec),flush=True)
    finally:model.close()
if __name__=='__main__':main()
