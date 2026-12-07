import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tokenizers
import transformers
from tokenizers import Tokenizer, models, decoders, pre_tokenizers, normalizers
from transformers import TokenizersBackend
from bench import load

root=Path(__file__).parent
stock,candidate=(load(root/n) for n in ('stock.py','candidate.py'))
print('versions',tokenizers.__version__,transformers.__version__)
for i in range(3):
    path=Path(f'/tmp/q4-tokenizer-{i}.json')
    native=Tokenizer.from_file(str(path))
    wrappers=[TokenizersBackend(tokenizer_object=native) for _ in range(2)]
    ids=sorted(set(native.get_vocab().values()))
    results=[]
    for api,t in zip((stock,candidate),wrappers):
        digest=hashlib.sha256()
        for start in range(0,len(ids),2048):
            result=api.convert_ids_list_to_tokens(t,ids[start:start+2048])
            digest.update(json.dumps(result,ensure_ascii=False).encode())
        results.append((api.get_leading_space_marker(t),digest.hexdigest()))
    assert results[0]==results[1]
    print('full-vocab',path.name,len(ids),*results[0],hashlib.sha256(path.read_bytes()).hexdigest())

def prep(pre,norm,decoder):
    native=Tokenizer(models.BPE(vocab={'a':0,'▁':1,'▁a':2},merges=[('▁','a')]))
    if pre: native.pre_tokenizer=pre
    if norm: native.normalizer=norm
    if decoder: native.decoder=decoder
    return native
def native_boundary(pre=None,norm=None,decoder=None,expected=None):
    native=prep(pre,norm,decoder)
    t=TokenizersBackend(tokenizer_object=native)
    with patch.object(Tokenizer,'to_str',side_effect=AssertionError('serialized complete vocabulary')) as serialize:
        assert candidate.get_leading_space_marker(t)==expected
        serialize.assert_not_called()
    assert stock.get_leading_space_marker(TokenizersBackend(tokenizer_object=native))==expected
norm=normalizers.Sequence([normalizers.Prepend('▁'), normalizers.Replace(' ','▁')])
dec=decoders.Sequence([decoders.Replace('▁',' '),decoders.ByteFallback(),decoders.Fuse(),decoders.Strip(' ',1,0)])
native_boundary()
native_boundary(pre=pre_tokenizers.Metaspace(),expected='▁')
native_boundary(pre=pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(),pre_tokenizers.Metaspace(replacement='_')]),expected='_')
native_boundary(norm=norm,decoder=dec,expected='▁')
native_boundary(norm=norm)
native_boundary(norm=norm,decoder=decoders.ByteLevel())
class Adapter:
    def to_str(self): return '{"pre_tokenizer":{"type":"Metaspace","replacement":"_"}}'
assert candidate.get_leading_space_marker(SimpleNamespace(backend_tokenizer=Adapter()))=='_'
assert candidate.get_leading_space_marker(SimpleNamespace()) is None
print('8 marker boundary cases passed')
