"""Keep the trainable embedding and LM head tied, including after resume."""
import json, os, shutil, tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file
from model_assets import FILES

def export(state, dest, assets, dtype):
    dest, assets = Path(dest), Path(assets)
    config=json.loads((assets/'config.json').read_text())
    if not config['tie_word_embeddings'] or 'lm_head.weight' in state:
        raise ValueError('expected one shared embedding matrix')
    config['torch_dtype']='float32' if dtype==torch.float32 else 'bfloat16'
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp=Path(temp)
        save_file(state,str(tmp/'model.safetensors'),metadata={'format':'pt'})
        (tmp/'config.json').write_text(json.dumps(config,indent=2))
        for name in FILES:
            if name!='config.json' and not name.startswith('model'):
                shutil.copyfile(assets/name,tmp/name)
        # Existing noncommitted snapshots can be replaced after a restart.
        if dest.exists():
            if dest.name=='step-0' or ((dest.parent/'LATEST').exists() and
                  dest.name=='step-'+(dest.parent/'LATEST').read_text().strip()):
                raise RuntimeError(f'cannot overwrite init or current recovery point: {dest}')
            shutil.rmtree(dest)
        tmp.rename(dest)

def write_hf(model, out_dir, assets, dtype):
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError('unexpected untied head')
    state={k:v.detach().to('cpu',dtype).contiguous() for k,v in model.state_dict().items()
           if k!='lm_head.weight'}
    export(state,out_dir,assets,dtype)

def save_state(model, optimizer, run_dir, step, assets, keep):
    root=Path(run_dir)/'state'
    out=root/f'step-{step}'
    write_hf(model,out,assets,torch.float32)
    torch.save(optimizer.state_dict(),out/'optimizer.pt')
    (root/'LATEST.tmp').write_text(str(step))
    os.replace(root/'LATEST.tmp',root/'LATEST')
    snapshots=sorted((int(p.name[5:]),p) for p in root.glob('step-*') if p.name[5:].isdigit())
    for k,p in snapshots[:-keep]:
        if k < step: shutil.rmtree(p)
