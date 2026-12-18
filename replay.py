import time,json,sys,hashlib,torch
from pathlib import Path
import vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_token2wav as q
root=Path('/out')
mode="fp32"
torch.backends.cuda.matmul.allow_tf32=mode=='tf32'
def linear(hidden_size,head_size,total_num_heads,**kw):
    return torch.nn.Linear(hidden_size,3*head_size*total_num_heads)
q.QKVParallelLinear=linear
cfg=q.Qwen2_5OmniToken2WavConfig.from_dict(json.loads((root/'config.json').read_text()))
cfg._attn_implementation='sdpa'
model=q.Qwen2_5OmniToken2WavModel(cfg)
torch.set_default_dtype(torch.bfloat16)
with torch.device('cuda'):
    model.code2wav_bigvgan_model=q.Qwen2_5OmniToken2WavBigVGANModel(cfg.bigvgan_config)
torch.set_default_dtype(torch.float32)
state=torch.load(root/'state.pt',map_location='cpu',weights_only=True)
model.load_state_dict(state,strict=True,assign=True)
model.cuda().eval()
dit=model.code2wav_dit_model
print('config',cfg.dit_config.block_size,dit.dtype,mode,torch.backends.cuda.matmul.allow_tf32)
import types,wave,importlib.util
torch.cuda.set_per_process_memory_fraction(0.075)
out=Path('/evidence')
def dump(label,row,model):
    ident=str(row['id'])
    args,kw=torch.load(root/(ident+'.pt'),map_location='cuda',weights_only=True)
    torch.cuda.manual_seed(row['seed'])
    torch.cuda.synchronize()
    t=time.perf_counter()
    x=model(*args,**kw).float().flatten().cpu()
    dt=time.perf_counter()-t
    assert torch.isfinite(x).all() and x.abs().max()>0
    with wave.open(str(out/f'{ident}-{label}.wav'),'wb') as f:
        f.setparams((1,2,24000,0,'NONE','NONE'))
        f.writeframes((x.clamp(-1,1)*32767).round().short().numpy().tobytes())
    print('MEASURE',ident,label,dt,len(x),hashlib.sha256(x.numpy().tobytes()).hexdigest(),flush=True)
    return x
spec=importlib.util.spec_from_file_location(q.__package__+'.baseline','baseline.py')
base=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=base
spec.loader.exec_module(base)
base.QKVParallelLinear=linear
def wrapper(mod,net,flag):
    mod._vllm_init_vllm_registered_model=lambda **k:net
    conf=types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=cfg),additional_config={'qwen25_dit_bf16':flag})
    w=mod.Qwen2_5OmniToken2WavForConditionalGenerationVLLM(vllm_config=conf)
    w.load_weights_without_buffers((k,v.detach()) for k,v in w.named_parameters())
    print('cache',sum(x.numel()*x.element_size() for k,x in w.named_buffers() if '_dit_bf16' in k))
    return w.eval()
with torch.inference_mode():
    older=base.Qwen2_5OmniToken2WavModel(cfg)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device('cuda'):
        older.code2wav_bigvgan_model=base.Qwen2_5OmniToken2WavBigVGANModel(cfg.bigvgan_config)
    torch.set_default_dtype(torch.float32)
    older.load_state_dict(state,strict=True,assign=True)
    older.cuda().eval()
    rows=json.load(open('plan.json'))['rows'][1:4]
    for label,net,mod in [('base',older,base),('off',model,q),('on',model,q)]:
        w=wrapper(mod,net,label=='on')
        for row in rows:dump(label,row,w)
