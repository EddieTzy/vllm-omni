import json,hashlib,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parent
(root/'refs').mkdir(exist_ok=True)
for item in json.loads((root/'corpus.json').read_text())['rows']:
    url=item['url']
    assert url.startswith('https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/')
    dest=root/'refs'/Path(item['ref_file']).name
    with urllib.request.urlopen(url,timeout=60) as resp:
        buf=resp.read()
    assert hashlib.sha256(buf).hexdigest()==item['ref_sha256']
    dest.write_bytes(buf)
