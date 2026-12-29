"""Bootstrap an isolated engine tree and verify previously obtained model files."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REV = 'b4bcd825858a268a3f9359c14ba0524e35359a82'
UPSTREAM = 'https://github.com/alisson-anjos/MAGI-2-ComfyUI.git'
def engine():
    path = ROOT / 'dual'
    if path.exists():
        raise SystemExit('dual already exists. Use a fresh checkout for a new install.')
    def git(*args):
        subprocess.run(['git','-c','core.autocrlf=false',*args],cwd=path,check=True)
    path.mkdir()
    git('init','-q')
    git('fetch','--depth=1',UPSTREAM,REV)
    git('checkout','--detach',REV)
    git('apply','--check','../dual.patch')
    git('apply','../dual.patch')
    shutil.copyfile(path/'backend/w4a8_ops.py',path/'backend/rows.py')
    git('apply','--check','../rows.patch')
    git('apply','../rows.patch')
    for src in path.rglob('*.py'):
        compile(src.read_bytes(),str(src),'exec')
    print('Engine ready',REV)

def models(fetch=False):
    root=Path(os.environ['MAGI_MODELS']).resolve()
    entries=json.loads((ROOT/'models.json').read_bytes())
    for item in entries:
        p=(root/item['path']).resolve()
        if not p.is_relative_to(root):
            raise ValueError(p)
        if fetch and not p.exists():
            from huggingface_hub import hf_hub_download
            import tempfile
            url=item['url']
            if not url.startswith('https://huggingface.co/'):
                raise ValueError('unexpected origin')
            repo,remote=url.removeprefix('https://huggingface.co/').split('/resolve/')
            rev,name=remote.split('/',1)
            p.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
                src=Path(hf_hub_download(repo,name,revision=rev,local_dir=tmp))
                check(src,item)
                # Windows rename fails if the destination already exists.
                src.rename(p)
        check(p,item)
        print('Verified',item['path'],flush=True)
def check(p,item):
    size=p.stat().st_size
    if size!=item['size']:raise ValueError(f'Wrong length: {p.name}')
    if len(item['digest'])==64:
        h=hashlib.sha256()
    else:
        h=hashlib.sha1(f'blob {size}\0'.encode())
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
    if h.hexdigest()!=item['digest']:raise ValueError(f'Wrong digest: {p.name}')

if __name__=='__main__':
    if not __debug__ or sys.platform!='win32':raise SystemExit('Windows Python with assertions required')
    ap=argparse.ArgumentParser()
    ap.add_argument('step',choices=['engine','models','download','stripe'])
    action=ap.parse_args().step
    if action=='engine':engine()
    elif action=='stripe':
        sys.path.insert(0,str(ROOT))
        import magi29stripe
        magi29stripe.stage()
    else:models(action=='download')
