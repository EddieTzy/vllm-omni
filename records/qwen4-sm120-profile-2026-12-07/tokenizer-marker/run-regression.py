from pathlib import Path
import sys
import tempfile
import pytest

root=Path(__file__).parent
up=Path(sys.argv[1]).read_text()
i=up.index('@pytest.mark.parametrize',up.index('def test_id_missing_from_tokenizer'))
j=up.index('def test_prompt_logprob_tokens_keep_spaces',i)
with tempfile.TemporaryDirectory() as work:
    path=Path(work)/'test_markers.py'
    path.write_text('import pytest\nfrom tokenizers import Tokenizer, decoders, models, normalizers\nfrom transformers import TokenizersBackend\nfrom bench import load\nfrom pathlib import Path\n' +
                    'api=load(Path('+repr(str(root/'candidate.py'))+'))\nget_leading_space_marker=api.get_leading_space_marker\nconvert_ids_list_to_tokens=api.convert_ids_list_to_tokens\n' +
                    (root/'regression-test.txt').read_text()+up[i:j])
    sys.exit(pytest.main(['-q',str(path)]))
