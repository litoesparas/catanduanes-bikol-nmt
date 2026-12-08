"""Fetch the original public base weights; never downloads/retrains an adapter."""
import json,hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download,HfApi
root=Path(__file__).resolve().parent
config=json.loads((root/'runtime_config.json').read_text())
repo=config['base_model'];revision=config['base_revision'];dest=root/'runtime/base_model'
dest.mkdir(parents=True,exist_ok=True)
for name in ['config.json','generation_config.json','pytorch_model.bin']:
    print('Downloading:',name,flush=True)
    hf_hub_download(repo,name,revision=revision,local_dir=dest)
info=HfApi().model_info(repo,revision=revision,files_metadata=True)
expected=next(x.lfs.sha256 for x in info.siblings if x.rfilename=='pytorch_model.bin')
hasher=hashlib.sha256()
with (dest/'pytorch_model.bin').open('rb') as f:
    while chunk:=f.read(1024*1024):hasher.update(chunk)
if hasher.hexdigest()!=expected:raise RuntimeError('Base weights failed SHA256 verification')
print('Verified base model in runtime/base_model. It is excluded from Git.',flush=True)
