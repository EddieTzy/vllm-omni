import torch
from vllm.third_party.deep_gemm import _C
fn=_C.get_theoretical_mk_alignment_for_contiguous_layout
print(fn)
print(getattr(fn,'_schemas',None))
try:fn(64,256)
except Exception as e: print(type(e).__name__,str(e))
