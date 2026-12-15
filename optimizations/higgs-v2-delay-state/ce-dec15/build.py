from pathlib import Path
import textwrap
p=Path('src/vllm_omni/model_executor/models/higgs_audio_v2/higgs_audio_v2_talker.py')
s=p.read_text()
orig=textwrap.dedent(s[s.index('    def _sample_audio_codes_upstream'):s.index('    def _apply_audio_mode_bias')]).replace('_sample_audio_codes_upstream','baseline',1)
lo=orig.index('        sorted_mask =')
hi=orig.index('    if temperature is None',lo)
fused=orig[:lo]+'''        if x.shape[0]:
            x=x.contiguous()
            width=x.shape[1]
            nucleus[(x.shape[0],)](cumprobs,sorted_idx,x,top_p,width,triton.next_power_of_2(width))
'''+orig[hi:]
def fast(s):
 return s.replace('    sampled = torch.empty','    if valid.all():\n        return torch.multinomial(probs, num_samples=1).squeeze(-1)\n    sampled = torch.empty')
Path('variants.py').write_text('''import torch, triton
import triton.language as tl
@triton.jit
def nucleus(cumulative,indices,masked,threshold,width:tl.constexpr,block:tl.constexpr):
    row=tl.program_id(0)
    k=tl.arange(0,block)
    prev=tl.load(cumulative+row*width+k-1,(k>0)&(k<width),other=0.)
    col=tl.load(indices+row*width+k,k<width,other=0)
    tl.store(masked+row*width+col,-float("inf"),(k<width)&(prev>threshold))

'''+orig+fast(orig).replace('def baseline','def direct')+fused.replace('def baseline','def mask')+fast(fused).replace('def baseline','def combined'))
