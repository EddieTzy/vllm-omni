import json
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer
from transformers import TokenizersBackend
from bench import load

arm=sys.argv[1]
api=load(Path(__file__).with_name(arm+'.py'))
tokenizer=TokenizersBackend(tokenizer_object=Tokenizer.from_file('/tmp/q4-tokenizer-0.json'))
ids=tokenizer.encode(' The answer is 42. 你好，世界！',add_special_tokens=False)
t=time.perf_counter_ns()
tokens=api.convert_ids_list_to_tokens(tokenizer,ids)
elapsed=(time.perf_counter_ns()-t)/1e6
print(json.dumps(dict(arm=arm,cold_ms=elapsed,tokens=tokens)))
