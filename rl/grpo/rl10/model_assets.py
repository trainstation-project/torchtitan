"""Fetch only the pinned model assets. Validate every file against the HF tree."""
from pathlib import Path
import hashlib, json, subprocess, tempfile
HERE = Path(__file__).resolve().parent
MODEL = 'trainstation-project/granite-4.1-3b-base-maths_code_if-11.1B'
REV = '19bad46bb7feac7dafa2cc8d3077e81e4ffab454'
ROOT = HERE.parents[2]
SOURCE = ROOT/'hf'/'pinned'/MODEL/REV
FILES = ('config.json', 'generation_config.json', 'chat_template.jinja', 'special_tokens_map.json',
         'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json',
         'model.safetensors.index.json', 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors')

def fetch():
    curl = ['curl','--fail','--silent','--show-error','--location','--proto','=https',
            '--retry','3','--connect-timeout','20','--speed-time','90','--speed-limit','1024']
    tree = json.loads(subprocess.check_output(curl+[f'https://huggingface.co/api/models/{MODEL}/tree/{REV}']))
    meta = {item['path']:item for item in tree}
    SOURCE.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        entry = meta[name]
        size = entry['size']
        def valid(path):
            if not path.is_file() or path.stat().st_size != size:
                return False
            with path.open('rb') as f:
                if entry.get('lfs'):
                    return hashlib.file_digest(f,'sha256').hexdigest() == entry['lfs']['oid']
                return hashlib.sha1(f'blob {size}\0'.encode()+f.read()).hexdigest() == entry['oid']
        out = SOURCE/name
        if not valid(out):
            with tempfile.NamedTemporaryFile(dir=SOURCE,delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                subprocess.run(curl+[f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}','-o',str(temp)],check=True)
                if not valid(temp):
                    raise ValueError('HF hash mismatch: '+name)
                temp.replace(out)
            finally:
                temp.unlink(missing_ok=True)
        print('verified',name,size,flush=True)
    (SOURCE/'verified.json').write_text(json.dumps({'id':MODEL,'revision':REV,'files':{k:meta[k] for k in FILES}},indent=2))

if __name__=='__main__': fetch()

