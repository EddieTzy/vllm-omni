import torch, triton
import triton.language as tl
@triton.jit
def nucleus(cumulative,indices,masked,threshold,width:tl.constexpr,block:tl.constexpr):
    row=tl.program_id(0)
    k=tl.arange(0,block)
    prev=tl.load(cumulative+row*width+k-1,(k>0)&(k<width),other=0.)
    col=tl.load(indices+row*width+k,k<width,other=0)
    tl.store(masked+row*width+col,-float("inf"),(k<width)&(prev>threshold))

def baseline(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Replicate the upstream HF ``LogitsProcessorList`` pipeline that
    ``HiggsAudioModel._sample_audio_tokens`` calls via
    ``logits_processor(None, next_audio_token_logits)``.

    Order (matching transformers' standard ``TemperatureLogitsWarper``,
    ``TopKLogitsWarper``, ``TopPLogitsWarper``):

    1. Divide by temperature.
    2. Top-k: keep the K largest, set others to -inf.
    3. Top-p (nucleus): keep the smallest prefix whose cumulative
       softmax probability is <= top_p; mask the rest. Always keep at
       least the top-1.
    4. Softmax → multinomial sample.

    ``logits`` shape: ``[N, V]``. Returns ``[N]`` of int sampled indices.
    """
    x = logits.float()
    if temperature is not None and temperature > 0.0 and temperature != 1.0:
        x = x / temperature
    if top_k is not None and 0 < top_k < x.shape[-1]:
        kth = x.topk(top_k, dim=-1).values[..., -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = x.sort(dim=-1, descending=True)
        cumprobs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        sorted_mask = cumprobs > top_p
        # Shift right by one so we always keep at least the top-1 token.
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        # Scatter back to original index space and apply.
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask.scatter_(-1, sorted_idx, sorted_mask)
        x = x.masked_fill(mask, float("-inf"))
    if temperature is None or temperature <= 0.0:
        return torch.argmax(x, dim=-1)
    probs = x.softmax(dim=-1)
    # Guard against any all-masked rows (shouldn't happen with the shift
    # above) — fall back to argmax of original logits.
    valid = probs.sum(dim=-1) > 0
    sampled = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    if valid.any():
        sampled[valid] = torch.multinomial(probs[valid], num_samples=1).squeeze(-1)
    if (~valid).any():
        sampled[~valid] = torch.argmax(logits[~valid].float(), dim=-1)
    return sampled

def direct(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Replicate the upstream HF ``LogitsProcessorList`` pipeline that
    ``HiggsAudioModel._sample_audio_tokens`` calls via
    ``logits_processor(None, next_audio_token_logits)``.

    Order (matching transformers' standard ``TemperatureLogitsWarper``,
    ``TopKLogitsWarper``, ``TopPLogitsWarper``):

    1. Divide by temperature.
    2. Top-k: keep the K largest, set others to -inf.
    3. Top-p (nucleus): keep the smallest prefix whose cumulative
       softmax probability is <= top_p; mask the rest. Always keep at
       least the top-1.
    4. Softmax → multinomial sample.

    ``logits`` shape: ``[N, V]``. Returns ``[N]`` of int sampled indices.
    """
    x = logits.float()
    if temperature is not None and temperature > 0.0 and temperature != 1.0:
        x = x / temperature
    if top_k is not None and 0 < top_k < x.shape[-1]:
        kth = x.topk(top_k, dim=-1).values[..., -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = x.sort(dim=-1, descending=True)
        cumprobs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        sorted_mask = cumprobs > top_p
        # Shift right by one so we always keep at least the top-1 token.
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False
        # Scatter back to original index space and apply.
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask.scatter_(-1, sorted_idx, sorted_mask)
        x = x.masked_fill(mask, float("-inf"))
    if temperature is None or temperature <= 0.0:
        return torch.argmax(x, dim=-1)
    probs = x.softmax(dim=-1)
    # Guard against any all-masked rows (shouldn't happen with the shift
    # above) — fall back to argmax of original logits.
    valid = probs.sum(dim=-1) > 0
    if valid.all():
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
    sampled = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    if valid.any():
        sampled[valid] = torch.multinomial(probs[valid], num_samples=1).squeeze(-1)
    if (~valid).any():
        sampled[~valid] = torch.argmax(logits[~valid].float(), dim=-1)
    return sampled

def mask(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Replicate the upstream HF ``LogitsProcessorList`` pipeline that
    ``HiggsAudioModel._sample_audio_tokens`` calls via
    ``logits_processor(None, next_audio_token_logits)``.

    Order (matching transformers' standard ``TemperatureLogitsWarper``,
    ``TopKLogitsWarper``, ``TopPLogitsWarper``):

    1. Divide by temperature.
    2. Top-k: keep the K largest, set others to -inf.
    3. Top-p (nucleus): keep the smallest prefix whose cumulative
       softmax probability is <= top_p; mask the rest. Always keep at
       least the top-1.
    4. Softmax → multinomial sample.

    ``logits`` shape: ``[N, V]``. Returns ``[N]`` of int sampled indices.
    """
    x = logits.float()
    if temperature is not None and temperature > 0.0 and temperature != 1.0:
        x = x / temperature
    if top_k is not None and 0 < top_k < x.shape[-1]:
        kth = x.topk(top_k, dim=-1).values[..., -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = x.sort(dim=-1, descending=True)
        cumprobs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        if x.shape[0]:
            x=x.contiguous()
            width=x.shape[1]
            nucleus[(x.shape[0],)](cumprobs,sorted_idx,x,top_p,width,triton.next_power_of_2(width))
    if temperature is None or temperature <= 0.0:
        return torch.argmax(x, dim=-1)
    probs = x.softmax(dim=-1)
    # Guard against any all-masked rows (shouldn't happen with the shift
    # above) — fall back to argmax of original logits.
    valid = probs.sum(dim=-1) > 0
    sampled = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    if valid.any():
        sampled[valid] = torch.multinomial(probs[valid], num_samples=1).squeeze(-1)
    if (~valid).any():
        sampled[~valid] = torch.argmax(logits[~valid].float(), dim=-1)
    return sampled

def combined(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Replicate the upstream HF ``LogitsProcessorList`` pipeline that
    ``HiggsAudioModel._sample_audio_tokens`` calls via
    ``logits_processor(None, next_audio_token_logits)``.

    Order (matching transformers' standard ``TemperatureLogitsWarper``,
    ``TopKLogitsWarper``, ``TopPLogitsWarper``):

    1. Divide by temperature.
    2. Top-k: keep the K largest, set others to -inf.
    3. Top-p (nucleus): keep the smallest prefix whose cumulative
       softmax probability is <= top_p; mask the rest. Always keep at
       least the top-1.
    4. Softmax → multinomial sample.

    ``logits`` shape: ``[N, V]``. Returns ``[N]`` of int sampled indices.
    """
    x = logits.float()
    if temperature is not None and temperature > 0.0 and temperature != 1.0:
        x = x / temperature
    if top_k is not None and 0 < top_k < x.shape[-1]:
        kth = x.topk(top_k, dim=-1).values[..., -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = x.sort(dim=-1, descending=True)
        cumprobs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        if x.shape[0]:
            x=x.contiguous()
            width=x.shape[1]
            nucleus[(x.shape[0],)](cumprobs,sorted_idx,x,top_p,width,triton.next_power_of_2(width))
    if temperature is None or temperature <= 0.0:
        return torch.argmax(x, dim=-1)
    probs = x.softmax(dim=-1)
    # Guard against any all-masked rows (shouldn't happen with the shift
    # above) — fall back to argmax of original logits.
    valid = probs.sum(dim=-1) > 0
    if valid.all():
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
    sampled = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    if valid.any():
        sampled[valid] = torch.multinomial(probs[valid], num_samples=1).squeeze(-1)
    if (~valid).any():
        sampled[~valid] = torch.argmax(logits[~valid].float(), dim=-1)
    return sampled

