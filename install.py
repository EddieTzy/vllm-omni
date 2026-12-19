from pathlib import Path
p=Path('vllm_omni/model_executor/models/qwen2_5_omni/qwen2_5_omni.py')
s=p.read_text()
s=s.replace('            self.set_custom_preprocess(self.talker_preprocess)','''            self.gpu_resident_buffer_keys = set()
            self.set_custom_preprocess(self.talker_preprocess)''')
a=s.index('            update_dict.setdefault("embed", {})["thinker_reply"]')
b=s.index('        return req_input_ids, req_embeds, update_dict',a)
s=s[:a]+'''            from pathlib import Path
            gpu=Path('/tmp/arm').read_text()=='B'
            key=("embed","thinker_reply")
            cond=torch.cat([reply_conditioning[1:],terminal_conditioning],dim=0).detach()
            if gpu:
                self.gpu_resident_buffer_keys.add(key)
            else:
                self.gpu_resident_buffer_keys.discard(key)
                cond=cond.to("cpu").contiguous()
            print('REPLY',cond.device,cond.shape,flush=True)
            update_dict.setdefault("embed", {})["thinker_reply"]=cond

'''+s[b:]
s=s.replace('            rows = thinker_reply[offset : offset + span_len]', '''            if offset==0:print('FIRSTDECODE',thinker_reply.device,flush=True)
            rows = thinker_reply[offset : offset + span_len]''')
p.write_text(s)
