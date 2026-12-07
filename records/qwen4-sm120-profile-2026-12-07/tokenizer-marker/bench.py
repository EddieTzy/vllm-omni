import argparse
import gc
import json
import random
import resource
import sys
import time
from pathlib import Path
from statistics import median
from types import ModuleType

from tokenizers import Tokenizer
from transformers import TokenizersBackend

root=Path(__file__).parent
def load(path):
    # TokenizerLike is only an annotation. Run all implementation code as-is.
    mod=ModuleType(path.stem)
    code=path.read_text().replace('from vllm.tokenizers import TokenizerLike','from typing import Any as TokenizerLike')
    exec(compile(code,str(path),'exec'),mod.__dict__)
    return mod

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model'); p.add_argument('arm'); p.add_argument('workload')
    args=p.parse_args()
    api=load(root/(args.arm+'.py'))
    backend=Tokenizer.from_file(args.model)
    tokenizer=TokenizersBackend(tokenizer_object=backend)
    ids=tokenizer.encode(' The answer is 42. 你好，世界！',add_special_tokens=False)
    gc.collect()
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.workload=='cpu-time':
        times=[]
        for i in range(7):
            if hasattr(tokenizer,api._CACHED_MARKER_KEY):
                delattr(tokenizer,api._CACHED_MARKER_KEY)
            start=time.perf_counter_ns()
            tokens=api.convert_ids_list_to_tokens(tokenizer,ids)
            times.append((time.perf_counter_ns()-start)/1e6)
        cached=[]
        for i in range(101):
            start=time.perf_counter_ns()
            api.convert_ids_list_to_tokens(tokenizer,ids)
            cached.append((time.perf_counter_ns()-start)/1e6)
        detail=dict(cold_ms=times,warm_ms=median(cached))
    else:
        import tracemalloc
        tracemalloc.start()
        tokens=api.convert_ids_list_to_tokens(tokenizer,ids)
        current,peak=tracemalloc.get_traced_memory()
        tracemalloc.stop()
        detail=dict(python_peak_bytes=peak)
    print(json.dumps(dict(model=Path(args.model).name,arm=args.arm,kind=args.workload,
                          marker=api.get_leading_space_marker(tokenizer),ids=ids,tokens=tokens,
                          rss_delta_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-rss,**detail),ensure_ascii=False))
if __name__=='__main__':main()
