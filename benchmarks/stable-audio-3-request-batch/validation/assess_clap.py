import json, wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import torch
from transformers import ClapModel, ClapProcessor
from client import PROMPTS, SEEDS

root=Path(__file__).resolve().parent
weights=root.parent/'sa3-clap-unfused'
processor=ClapProcessor.from_pretrained(weights,local_files_only=True)
encoder=ClapModel.from_pretrained(weights,local_files_only=True,weights_only=True).eval().cuda()
def embedded(out):
    if not isinstance(out,torch.Tensor): out=out.pooler_output
    return torch.nn.functional.normalize(out.float(), dim=-1)
@torch.inference_mode()
def run():
    inputs=processor(text=PROMPTS, padding=True,return_tensors='pt').to('cuda')
    text=embedded(encoder.get_text_features(**inputs))
    rows=[]
    for seeds in SEEDS:
        for steps in (8,50):
            for i,seed in enumerate(seeds):
                clips=[]
                for name in ('single','batch','partner'):
                    with wave.open(str(root/f'{name}-{i}-{seed}-{steps}.wav')) as w:
                        mono=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32).reshape(-1,2).mean(1)/32768
                        clips.append(resample_poly(mono,160,147))
                inputs=processor(audio=clips,sampling_rate=48000,return_tensors='pt').to('cuda')
                emb=embedded(encoder.get_audio_features(**inputs))
                scores=(emb@text.T).tolist()
                rows.append(dict(index=i,seed=seed,steps=steps,scores=scores,pair_similarity=float(emb[0]@emb[1]),partner_similarity=float(emb[1]@emb[2])))
    (root/'clap.json').write_text(json.dumps(rows,indent=2))
run()
