import ast,pathlib,textwrap,shutil
root=pathlib.Path('src/vllm_omni/model_executor/models/higgs_audio_v2')
dst=root/'higgs_audio_v2_talker.py'
src=pathlib.Path('../bstream37/Asrc')/root.relative_to('src')/dst.name
shutil.copy(src.with_name('delay_pattern_mask.py'),root/'baseline_mask.py')
s=src.read_text()
with dst.open('a') as out:
 for cls in ast.parse(s).body:
  if not isinstance(cls,ast.ClassDef) or cls.name not in ['HiggsAudioV2Sampler','HiggsAudioV2TalkerForConditionalGeneration']:continue
  for fn in cls.body:
   if isinstance(fn,ast.FunctionDef) and fn.name in ['sample_step','_dispatch_audio_codes','_current_codes_by_request']:
    method=textwrap.dedent(''.join(s.splitlines(True)[fn.lineno-1:fn.end_lineno]))
    method=method.replace('def '+fn.name+'(', 'def _orig_'+fn.name+'(').replace('from .delay_pattern_mask import','from .baseline_mask import')
    out.write('\n'+method+'\n')
 out.write(open('hook.txt').read())
