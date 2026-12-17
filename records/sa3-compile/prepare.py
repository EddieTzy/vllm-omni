import json
from pathlib import Path
from huggingface_hub import snapshot_download
root=Path('/study/model')
revision='c397d9a6912dc8b1f71a80e7b9673f4d307e7f8c'
snapshot_download('stabilityai/stable-audio-3-medium-base',revision=revision,local_dir=root,allow_patterns=['*.json','*.safetensors','*.pt','t5gemma-b-b-ul2/*'],max_workers=4)
(root/'model_index.json').write_text(json.dumps({'_class_name':'StableAudio3Pipeline'}))
(root/'transformer').mkdir(exist_ok=True)
(root/'transformer/config.json').write_text('{}')
print('MODEL_READY',revision,flush=True)
