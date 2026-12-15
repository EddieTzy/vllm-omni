import pathlib,json,hashlib,unicodedata,sys,random
import numpy as np,soundfile as sf,torch,onnxruntime as ort
from scipy.signal import resample_poly
from transformers import WhisperProcessor,WhisperForConditionalGeneration
from vllm_omni.model_executor.models.cosyvoice3.utils import extract_spk_embedding
root=pathlib.Path(sys.argv[1])

from opencc import OpenCC
cc=OpenCC('t2s')
def norm(s):return ''.join(c for c in cc.convert(unicodedata.normalize('NFKC',s)).lower() if c.isalnum())
def dist(a,b):
 v=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  u=[i]
  for j,y in enumerate(b,1):u.append(min(u[-1]+1,v[j]+1,v[j-1]+(x!=y)))
  v=u
 return v[-1]
torch.set_grad_enabled(False)
torch.manual_seed(773)
torch.set_num_threads(3)
processor=WhisperProcessor.from_pretrained(root/'asr-model',local_files_only=True)
model=WhisperForConditionalGeneration.from_pretrained(root/'asr-model',local_files_only=True,dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
model.generation_config.forced_decoder_ids=None
opt=ort.SessionOptions();opt.intra_op_num_threads=3
camp=ort.InferenceSession(str(root/'campplus.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
def embed(a):
 x=extract_spk_embedding(a,camp,'cpu').flatten().numpy()
 return x/np.linalg.norm(x)
work=pathlib.Path(__file__).resolve().parent
rows=json.loads((work/'corpus.json').read_text())['rows']
refs={i:embed(sf.read(work/'refs'/r['ref_file'],dtype='float32')) for i,r in enumerate(rows)}
for lang in ['en','zh']:
 files=sorted([p for p in work.glob('*/*.pcm') if rows[int(p.stem.split('-')[-1])]['language']==lang],key=lambda p:(p.name,p.parent.name))
 assert len(files)==288
 print('files',len(files),flush=True)
 for j in range(0,len(files),16):
  batch=files[j:j+16]
  raw=[np.fromfile(p,dtype='<i2') for p in batch]
  waves=[x.astype('float32')/32768 for x in raw]
  feat=processor([resample_poly(a,2,3) for a in waves],sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
  out=model.generate(input_features=feat.input_features.to('cuda',torch.float16),attention_mask=feat.attention_mask.cuda(),language=lang,task='transcribe',do_sample=False,max_new_tokens=128)
  for p,x,a,t in zip(batch,raw,waves,processor.batch_decode(out,skip_special_tokens=True)):
   flag,seq,num=p.stem.split('-');i=int(num)
   hyp=norm(t);gt=norm(rows[i]['input'])
   e=embed((a,24000))
   print(json.dumps(dict(tag=p.parent.name,flag=flag,i=i,lang=lang,seq=int(seq),gt=gt,hyp=hyp,err=dist(gt,hyp),sim=float(e@refs[i]),clip=int(((x==-32768)|(x==32767)).sum()),rms=float(10*np.log10(np.mean(a*a)+1e-12)),samples=len(x),sha=hashlib.sha256(x.tobytes()).hexdigest()),ensure_ascii=False),flush=True)
