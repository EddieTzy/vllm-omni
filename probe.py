
def _profile_c8():
    import time
    from pathlib import Path
    cls=Qwen2_5OmniTalkerForConditionalGeneration
    orig=cls.compute_logits
    prof=None
    start=None
    times=[]
    def wrapped(self,hidden_states,*args,**kwargs):
        nonlocal prof,start
        n=hidden_states.shape[0]
        if start is None and n>=2 and Path('/tmp/collect').exists():start=0
        if start is not None:
            start+=1
            times.append((start,n,time.perf_counter_ns()))
            if start%1000==0:
                with open('/result/gaps.txt','a') as f:
                    f.writelines('%d %d %d\n'%row for row in times)
                times.clear()
            if start==1800:
                prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True)
                prof.start()
            if start==1848:
                prof.stop()
                prof.export_chrome_trace('/result/c8.json')
                prof=None
        return orig(self,hidden_states,*args,**kwargs)
    cls.compute_logits=wrapped
_profile_c8()
