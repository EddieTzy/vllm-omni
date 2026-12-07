import asyncio
import json
from pathlib import Path
import aiohttp

async def quality():
    url='http://127.0.0.1:18435'
    facts=[('Lima','Peru'),('Oslo','Norway'),('Paris','France'),('Tokyo','Japan'),('Berlin','Germany'),('Rome','Italy')]
    context='The archive lists each city and the country where its office is located. '
    sentences=' '.join(f'The office in {city} is in {country}.' for city,country in facts)
    async with aiohttp.ClientSession() as session:
        async with session.get(url+'/v1/models') as r: model=(await r.json())['data'][0]['id']
        output=[]
        for repeat in (1,48):
            for city,country in facts:
                prompt=context+(sentences+' ')*repeat+f'\nQuestion: In which country is the office in {city}?\nAnswer in one word.\nAnswer:'
                async with session.post(url+'/v1/completions',json=dict(model=model,prompt=prompt,temperature=0,max_tokens=12,logprobs=5)) as r:
                    r.raise_for_status()
                    body=await r.json()
                    choice=body['choices'][0]
                    output.append(dict(city=city,country=country,n=body['usage']['prompt_tokens'],text=choice['text'],logprobs=choice['logprobs']))
    patched='num_tokens >= 512 and w_up.shape' in Path('/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/hyperconnection.py').read_text()
    Path('/work/quality-'+('b' if patched else 'a')+'.json').write_text(json.dumps(output,ensure_ascii=False))
if __name__=='__main__': asyncio.run(quality())
