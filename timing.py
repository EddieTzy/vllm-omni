
def _log_timing():
    import time
    from pathlib import Path
    orig = Qwen2_5OmniTalkerForConditionalGeneration.compute_logits
    history=[]
    def record(self,hidden_states):
        history.append((time.perf_counter_ns(),hidden_states.shape[0]))
        if len(history)==500:
            with open('/result/gaps.txt','a') as f:
                a=Path('/tmp/arm').read_text() if Path('/tmp/arm').exists() else 'w'
                f.writelines('%s %d %d\n'%(a,t,n) for t,n in history)
            history.clear()
        return orig(self,hidden_states)
    Qwen2_5OmniTalkerForConditionalGeneration.compute_logits=record
_log_timing()
