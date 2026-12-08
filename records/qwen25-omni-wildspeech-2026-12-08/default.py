from pathlib import Path
import json,time,hashlib,torch,os,soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from transformers import Qwen2_5OmniForConditionalGeneration as Model,Qwen2_5OmniProcessor as Processor
path='/study/Qwen2.5-Omni-7B'
processor=Processor.from_pretrained(path)
model=Model.from_pretrained(path,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
conv=[{'role':'system','content':[{'type':'text','text':'You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.'}]},{'role':'user','content':[{'type':'audio'},{'type':'text','text':'请用中文重复你听到的这句话。'}]}]
dit = model.token2wav.code2wav_dit_model
original = dit.forward
graph = None
buffers = {}
signature = None
trials = []
def replay(**kwargs):
    global graph, signature, result, calls
    calls += 1
    key = tuple((name,(v.shape,v.dtype,v.device) if torch.is_tensor(v) else v) for name,v in kwargs.items())
    if graph is None or key != signature:
        signature = key
        buffers.update({k:v.clone() if torch.is_tensor(v) else v for k,v in kwargs.items()})
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = original(**buffers)
    else:
        assert key == signature
    for k,v in kwargs.items():
        if torch.is_tensor(v):
            buffers[k].copy_(v)
    graph.replay()
    return result.clone()

wav = model.token2wav.forward
def timed_wav(*args,**kwargs):
    global wav_ms
    torch.cuda.synchronize()
    start = time.perf_counter()
    audio = wav(*args,**kwargs)
    torch.cuda.synchronize()
    wav_ms = (time.perf_counter()-start)*1000
    return audio
model.token2wav.forward = timed_wav
conv[1]['content']=[{'type':'audio'}]
prompt=processor.apply_chat_template(conv,add_generation_prompt=True,tokenize=False)
rows=json.loads(Path('/study/manifest.json').read_text())
os.chdir('/study')
print('VERSIONS',torch.__version__,__import__('transformers').__version__,flush=True)
with torch.inference_mode():
    for ix,row in enumerate(rows):
        wave,sr=sf.read(row['path'],dtype='float32')
        if wave.ndim==2:
            wave=wave.mean(axis=1)
        d=gcd(sr,16000)
        wave=resample_poly(wave,16000//d,sr//d)
        order=[False,True] if ix%2==0 else [True,False]
        for enabled in order:
            graph=None
            buffers.clear()
            calls=0
            dit.forward=replay if enabled else original
            torch.manual_seed(83)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            x=processor(text=prompt,audio=[wave],return_tensors='pt',padding=True).to('cuda')
            ids,audio=model.generate(**x,speaker='Chelsie',thinker_do_sample=False,thinker_max_new_tokens=1024,talker_max_new_tokens=4096)
            pcm=audio.float().cpu().numpy()
            total=time.perf_counter()-start
            tokens=ids[0,x.input_ids.shape[1]:].tolist()
            record=dict(id=row['id'],warmup=ix==0,graph=enabled,wav_ms=wav_ms,total_ms=total*1000,
                        input_s=len(wave)/16000,output_s=pcm.size/24000,calls=calls,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                        text_tokens=len(tokens),last_token=tokens[-1:] ,pcm_sha=hashlib.sha256(pcm.tobytes()).hexdigest(),
                        text_sha=hashlib.sha256(str(tokens).encode()).hexdigest())
            print('MEASURE',json.dumps(record),flush=True)
            with open('paired.jsonl','a') as f:
                print(json.dumps(record),file=f)
