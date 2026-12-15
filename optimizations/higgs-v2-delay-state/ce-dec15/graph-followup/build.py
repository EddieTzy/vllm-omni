from pathlib import Path
import sys
arm=sys.argv[1]
root=Path(arm+'src/vllm_omni')
model=root/'model_executor/models/higgs_audio_v2'
runner=root/'worker_v2/omni_ar_model_runner.py'
s=runner.read_text()
mark='        if hidden_state_slices is not None:\n            # The slices view'
assert s.count(mark)==1
s=s.replace(mark,'''        if getattr(self.model,"mrv2_forward_returns_tensor",False) is True:
            self.model_state._host = (tuple(input_batch.req_ids[:input_batch.num_reqs]),
                async_output.sampled_token_ids_np, async_output.num_sampled_tokens_np, async_output.copy_event)
'''+mark)
runner.write_text(s)
p=model/'model_state.py'
s=p.read_text().replace('import torch','import torch\nimport time\nfrom pathlib import Path')
i=s.index('        previous = req_states.last_sampled_tokens')
j=s.index('    def prepare_dummy_inputs',i)
s=s[:i]+'''        mode=getattr(self,'_phase','ordinary')
        reuse='reuse' in mode
        shadow=mode=='shadow'
        verdict=None
        if reuse or shadow:
            with torch.profiler.record_function("guard_cpu") if mode.startswith("trace") else nullcontext():
                host=getattr(self,'_host',None)
                if host and host[3].query():
                    keys,ids,counts,_=host
                    by_id=dict(zip(keys,zip(ids.reshape(-1).tolist(),counts.reshape(-1).tolist())))
                    verdict=all(by_id.get(k)==(self.model.config.audio_token_id,1) for k in batch.req_ids)
            if reuse and verdict is not None:
                return verdict
        with torch.profiler.record_function("guard_gpu") if mode.startswith("trace") else nullcontext():
            previous = req_states.last_sampled_tokens.cpu().numpy().reshape(-1)
            ref=bool((previous[batch.idx_mapping_np] == self.model.config.audio_token_id).all())
        if shadow:
            print("CHECK",len(batch.req_ids),ref,verdict,flush=True)
            if verdict is not None and verdict!=ref: raise RuntimeError("decision mismatch")
        return ref

'''+s[j:]
s=s.replace('import time','from contextlib import nullcontext')
mark='        inputs = super().prepare_inputs(input_batch, req_states)'
s=s.replace(mark,'''        if input_batch.num_tokens > input_batch.num_reqs:
            phase=Path('/data/h2next15/phase').read_text().strip()
            if getattr(self,'_phase',None)!=phase:
                self._phase=phase
                self._seen=0
                if phase.endswith(tuple('0123456789')):
                    torch.cuda.manual_seed(2345+int(phase.split('-')[1]))
'''+mark)
s=s.replace('        n = input_batch.num_reqs','''        if getattr(self,"_phase","").startswith("trace"):
            self._seen+=1
            if self._seen==8:
                self._pr=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
                self._pr.start()
            if self._seen==28:
                self._pr.stop()
                self._pr.export_chrome_trace("/data/h2next15/"+Path.cwd().name+self._phase+".json")
        n = input_batch.num_reqs''')
if arm=='G':
 s=s.replace('model.config.hidden_size','model.config.num_codebooks').replace('dtype=self.dtype','dtype=torch.long').replace('audio_decode_embeds','audio_decode_codes').replace('self.model.embed_audio_codes(torch.stack(frames, dim=1))','torch.stack(frames, dim=0)')
 q=model/'higgs_audio_v2_talker.py'
 t=q.read_text().replace('if (audio_embeds := kwargs.get("audio_decode_embeds")) is not None:', '''if (frames := kwargs.get("audio_decode_codes")) is not None:
            audio_embeds = self.embed_audio_codes(frames.T.contiguous())''')
 q.write_text(t)
p.write_text(s)
