from pathlib import Path
p=Path('esrc/vllm_omni/model_executor/models/higgs_audio_v2/higgs_audio_v2_talker.py')
s=p.read_text().replace('/data/ce15/mode','/data/h2diag15/mode').replace('E=_default,C=', 'E=_default,X=_variants.combined,C=').replace('mode.startswith("E")','mode.startswith(("E","X"))')
s=s.replace('        if mode!=_last:', '        if mode!=_last:').replace('            _last=mode','''            _last=mode
            if mode.startswith("Eprof"):
                def _timed(*a,**kw):
                    with torch.profiler.record_function("higgs_draw"):
                        return _default(*a,**kw)
                _cls._sample_audio_codes_upstream=staticmethod(_timed)''')
p.write_text(s)
p=Path('esrc/vllm_omni/worker_v2/omni_model_runner.py')
s=p.read_text()
k='                replayed = self.cudagraph_manager.run_fullgraph(batch_desc)'
assert s.count(k)==1
s=s.replace(k,'''                label=getattr(self.model,"_screen_tag","")
                if label=="Eprof":
                    nprof=getattr(self,"_profile_count",0)
                    self._profile_count=nprof+1
                    if nprof==8:
                        self._pr=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
                        self._pr.start()
                    if nprof==28:
                        self._pr.stop()
                        self._pr.export_chrome_trace("/data/h2diag15/higgs.json")
                    with torch.profiler.record_function("higgs_graph"):
                        replayed = self.cudagraph_manager.run_fullgraph(batch_desc)
                else:
                    replayed = self.cudagraph_manager.run_fullgraph(batch_desc)''')
k='                hidden_states, self._last_aux_output = self._split_fullgraph_output(replayed)'
assert s.count(k)==1
s=s.replace(k,k+'''
                if label=="Eshadow":
                    n=input_batch.num_reqs
                    snapshot=hidden_states[:n].clone()
                    with self._forward_context(attn_metadata,self.vllm_config,
                        num_tokens=n,num_actual_tokens=n,in_profile_run=False,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        num_tokens_across_dp=None,
                        batch_descriptor=BatchDescriptor(num_tokens=n,num_active_loras=batch_desc.num_active_loras),
                        slot_mapping=slot_mappings_by_layer,skip_compiled=True,is_padding=input_batch.is_padding):
                        ref=self.model(**model_inputs)[:n]
                    diff=(ref!=snapshot).any(dim=-1)
                    print("H2CHECK",n,int(diff.sum()),float((snapshot-ref).abs().amax()),int(snapshot.numel()),flush=True)
''')
p.write_text(s)
