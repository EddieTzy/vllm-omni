from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text()
i=s.index('        # Run model.',s.index('    def execute_model('))
s=s[:i]+'''        phase = None
        if not dummy_run and num_reqs in (1, 4, 16) and num_toks == 3*num_reqs and max_query_len == 3:
            import collections
            if not hasattr(self, "_phase_counts"):
                self._phase_counts = collections.Counter()
            if self._phase_counts[num_reqs] < 64:
                phase = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                phase[0].record()
                self._phase_counts[num_reqs] += 1
        self._arena_phase = phase

'''+s[i:]
i=s.index('        self.kv_connector.finish_forward()',i)
s=s[:i]+'''        if phase is not None:
            phase[1].record()
'''+s[i:]
i=s.index('            with self.draft_context():',s.index('        # Postprocess results and update request states.'))
s=s[:i]+'''            phase = getattr(self, "_arena_phase", None)
            if phase is not None:
                phase[2].record()
'''+s[i:]
i=s.index('            if self.pcp_manager is not None:',i)
s=s[:i]+'''            if phase is not None:
                phase[3].record()
                phase[3].synchronize()
                with open("/work/phases.tsv","a") as f:
                    print(input_batch.num_reqs, phase[0].elapsed_time(phase[1]), phase[1].elapsed_time(phase[2]), phase[2].elapsed_time(phase[3]),file=f)
                self._arena_phase = None
'''+s[i:]
Path('phase-runner.py').write_text(s)
