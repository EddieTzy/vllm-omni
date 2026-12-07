import statistics,time
from vllm.utils import deep_gemm as dg
from vllm.model_executor.layers.fused_moe.deep_gemm_utils import compute_aligned_M_and_alignment
print('module',dg._import_deep_gemm().__name__)
for n in [1,8,32,1024]:
    groups=256
    expected=n*8
    direct=dg._import_deep_gemm().get_theoretical_mk_alignment_for_contiguous_layout((expected+groups-1)//groups)
    try: result=dg.get_theoretical_mk_alignment_for_contiguous_layout(expected,groups)
    except RuntimeError as err: result=str(err)
    print('M',n,'direct',direct,'wrapper',result,'effective',compute_aligned_M_and_alignment(n,8,256,128,None),flush=True)
times=[]
for rep in range(7):
    start=time.perf_counter_ns()
    for _ in range(2000):compute_aligned_M_and_alignment(8,8,256,128,None)
    times.append((time.perf_counter_ns()-start)/2000/1000)
print('cpu_helper_median_us',statistics.median(times),flush=True)
