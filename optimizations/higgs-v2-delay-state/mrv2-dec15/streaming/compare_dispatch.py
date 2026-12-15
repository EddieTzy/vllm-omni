"""Compare two real Talker dispatchers with controlled LM inputs and codebook logits."""
import importlib.util, sys, torch, numpy as np
from pathlib import Path
from types import SimpleNamespace
from vllm_omni.model_executor.models.higgs_audio_v2 import higgs_audio_v2_talker as optimized
name = optimized.__package__ + '.baseline'
spec = importlib.util.spec_from_file_location(name,Path(sys.argv[1]))
base = importlib.util.module_from_spec(spec)
sys.modules[name]=base
spec.loader.exec_module(base)
torch.manual_seed(1407)
models=[]
for module in (base,optimized):
    m=object.__new__(module.HiggsAudioV2TalkerForConditionalGeneration)
    m.config=SimpleNamespace(audio_bos_token_id=3,audio_token_id=4,audio_eos_token_id=5,audio_delay_token_id=9,
                              audio_stream_bos_id=62,audio_stream_eos_id=63,num_codebooks=8,codebook_size=64)
    m._audio_state_uses_request_ids=True
    m.__dict__['audio_lm_head']=lambda h:h.clone()
    models.append(m)
assert models[1]._use_device_delay(torch.empty(1,device='cuda'))
for step in range(40):
    keys=['steady','reset','tail'] if step<20 else ['steady','reset']
    if step in (6,12,22):
        for m in models:
            m.on_requests_finished(['reset','missing'])
    if step==20:
        for m in models:
            m.on_requests_finished(['tail'])
    if step%2: keys.reverse()
    if step%4==0: keys.append('prefill')
    if step%5==0: keys.append('text')
    prev=[2 if k=='text' else 3 if step==0 or k=='prefill' or (k=='reset' and step in (6,12,22)) else 4 for k in keys]
    n=len(keys)
    hidden=torch.randn(n,8,64,device='cuda')
    hidden[:,:,63]=-100
    hidden[:,:,7]=5
    if step==11: hidden[keys.index('tail'),0,63]=100
    hidden=hidden.flatten(1)
    batch=SimpleNamespace(num_reqs=n,cu_num_logits_np=np.arange(n+1))
    results=[]
    for i,m in enumerate(models):
        torch.manual_seed(1000+step)
        logits=torch.arange(10,device='cuda',dtype=torch.float32).repeat(n,1)
        if i: m._bias_device_audio(logits,torch.tensor(prev,device='cuda'),keys)
        else: m._apply_audio_mode_bias(logits,None,request_ids=keys,row_prev_tokens=prev)
        tokens=logits.argmax(-1)
        if 'text' in keys: tokens[keys.index('text')]=2
        if step==19: assert tokens[keys.index('tail')].item()==5
        out=SimpleNamespace(sampled_token_ids=tokens[:,None],num_sampled=torch.tensor([int(k!='prefill') for k in keys],device='cuda'))
        m._dispatch_audio_codes(out,hidden,None,request_ids=keys)
        rows=m._current_codes_by_request(batch)['codes']['audio']
        assert 'prefill' not in m._audio_state and 'text' not in m._audio_state
        results.append([logits.cpu(),torch.cuda.get_rng_state(),*[r.cpu() for r in rows]])
    for a,b in zip(*results,strict=True):torch.testing.assert_close(a,b,atol=0,rtol=0)
    for key,state in models[0]._audio_state.items():
        assert torch.equal(state['audio_out_ids'][:,-7:],models[1]._audio_state[key]['audio_out_ids'])
for m in models:
    m.on_requests_finished(['steady','reset'])
    assert not m._audio_state
print('PASS 40 steps, identical biased logits, published codec frames, last 7 history columns and CUDA RNG states. Cleanup passed.')
