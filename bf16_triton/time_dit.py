
def _capture_q25():
    import json,time,hashlib
    from pathlib import Path
    cls=Qwen2_5OmniToken2WavDiTModel
    orig=cls.sample
    global _project
    from dit_bf16 import project
    weights={}
    active="base"
    def dispatch(layer,x,enabled):
        if active=="base":return layer(x)
        k=x.shape[-1]
        if x.numel()<64*k or not x.is_contiguous():return layer(x)
        assert x.dtype==layer.weight.dtype==layer.bias.dtype==torch.float32
        if layer not in weights:
            weights[layer]=layer.weight.to(torch.bfloat16)
        if active=="triton":return project(x,weights[layer],layer.bias)
        y=torch.mm(x.view(-1,k).bfloat16(),weights[layer].T,out_dtype=torch.float32)
        return y.add_(layer.bias).view(*x.shape[:-1],-1)
    _project=dispatch
    def sample(self,*args,**kw):
        if not Path('/tmp/mode').exists():return orig(self,*args,**kw)
        nonlocal active
        mode,seed=Path('/tmp/mode').read_text().split()
        active=mode
        assert all(b.attn.use_tf32 and b.ff.use_tf32 for b in self.transformer_blocks)
        assert not torch.backends.cuda.matmul.allow_tf32
        torch.cuda.manual_seed(int(seed))
        torch.cuda.synchronize()
        start=time.perf_counter()
        mel=orig(self,*args,**kw)
        torch.cuda.synchronize()
        dt=time.perf_counter()-start
        if mode!="base": assert len(weights)==88,len(weights)
        torch.save(mel.detach().cpu(),f"/result/{seed}-{mode}.pt")
        def sha(x):return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        print('DITROW',json.dumps(dict(cache_bytes=sum(w.numel()*w.element_size() for w in weights.values()),mode=mode,seed=seed,dt=dt,code=sha(args[2]),mel=sha(mel))),flush=True)
        return mel
    cls.sample=sample
_capture_q25()
