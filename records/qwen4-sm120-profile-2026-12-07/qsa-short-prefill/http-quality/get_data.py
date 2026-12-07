import concurrent.futures
import json
from pathlib import Path
import urllib.request
from urllib.parse import urlencode

subjects=['abstract_algebra','computer_security','high_school_biology','professional_law']
def load(pair):
    subject,split=pair
    args=dict(dataset='cais/mmlu',config=subject,split=split,offset=0,length=80 if split=='test' else 5)
    url='https://datasets-server.huggingface.co/rows?'+urlencode(args)
    with urllib.request.urlopen(url,timeout=50) as f:
        rows=json.load(f)['rows']
    return subject,split,[r['row'] for r in rows]
def format_question(q):
    return q['question']+'\n'+'\n'.join(f'{c}. {v}' for c,v in zip('ABCD',q['choices']))+'\nAnswer:'
def main():
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        rows={(s,t):v for s,t,v in pool.map(load,[(s,t) for s in subjects for t in ['test','dev']])}
    data=[]
    for sub in subjects:
        shots='\n\n'.join(format_question(q)+' '+'ABCD'[q['answer']] for q in rows[sub,'dev'])
        assert len(rows[sub,'test'])==80 and len(rows[sub,'dev'])==5
        for i,q in enumerate(rows[sub,'test']):
            prompt='The following are multiple choice questions (with answers) about '+sub.replace('_',' ')+'.\n\n'+shots+'\n\n'+format_question(q)
            data.append(dict(id=f'{sub}/{i}',prompt=prompt,answer='ABCD'[q['answer']]))
    import random
    random.Random(35).shuffle(data)
    Path('dataset.json').write_text(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':main()
