from pathlib import Path
import shutil,sys
a=sys.argv[1]
root=Path(a+'profsrc/vllm_omni')
shutil.copytree(a+'src/vllm_omni',root,ignore=shutil.ignore_patterns('__pycache__'))
p=root/'model_executor/models/higgs_audio_v2/higgs_audio_v2_talker.py'
s=p.read_text()
s+='''

from pathlib import Path as _Path
_cls=HiggsAudioV2TalkerForConditionalGeneration
_orig=_cls.prepare_runner_inputs
_draw=_cls._sample_audio_codes_upstream
def _probe(self, **kwargs):
    if kwargs['input_ids'].numel()>len(kwargs['req_ids']):
        f=_Path('/data/ceprod15/probe')
        self._diag=f.read_text().strip() if f.exists() else ""
        if self._diag.startswith("seed-"):
            torch.cuda.manual_seed(2345+int(self._diag.split("-")[1]))
    return _orig(self,**kwargs)
def _timed(*args,**kw):
    with torch.profiler.record_function('higgs_draw'):
        return _draw(*args,**kw)
_cls.prepare_runner_inputs=_probe
_cls._sample_audio_codes_upstream=staticmethod(_timed)
'''
p.write_text(s)
p=root/'worker_v2/omni_model_runner.py'
shutil.copyfile("final_runner.py",p)
s=p.read_text()
k='                replayed = self.cudagraph_manager.run_fullgraph(batch_desc)'
assert s.count(k)==1
s=s.replace(k,'''                if getattr(self.model,"_diag","")=="profile":
                    nprof=getattr(self,"_profile_count",0)
                    self._profile_count=nprof+1
                    if nprof==8:
                        self._pr=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
                        self._pr.start()
                    if nprof==28:
                        self._pr.stop()
                        self._pr.export_chrome_trace("/data/ceprod15/ARM-trace.json")
                    with torch.profiler.record_function("higgs_graph"):
                        replayed = self.cudagraph_manager.run_fullgraph(batch_desc)
                else:
                    replayed = self.cudagraph_manager.run_fullgraph(batch_desc)'''.replace('ARM',a))
p.write_text(s)
