# Equal instrumentation for both arms; scheduler setting selected before each isolated request.
import pathlib as _pl
_orig_get_decision = RequestScheduler.get_admission_wait_decision
def _verify_decision(self, **args):
    self.od_config.request_batch_max_wait_ms = float(_pl.Path('/work/sa3-b2-verify/schedule').read_text())
    return _orig_get_decision(self, **args)
RequestScheduler.get_admission_wait_decision = _verify_decision
