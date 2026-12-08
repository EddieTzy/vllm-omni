from pathlib import Path
import random,json,urllib.request as u
from concurrent.futures import ThreadPoolExecutor
ids=random.Random(20261208).sample(range(1100),13)
def get(i):
    base='https://datasets-server.huggingface.co/rows?dataset=tencent%2FWildSpeech-Bench&config=default&split=train'
    row=json.load(u.urlopen(f'{base}&offset={i}&length=1'))['rows'][0]['row']
    path=f'audio-{i}.wav'
    u.urlretrieve(row['audio'][0]['src'],path)
    return dict(id=i,path=path,task=row['taskType'],prompt=row['user_query'])
Path('manifest.json').write_text(json.dumps(list(ThreadPoolExecutor(4).map(get,ids)),indent=2,ensure_ascii=False))
