"""Recompute local MP4 hashes and compare recorded tensor hashes without CUDA."""
import hashlib,json,statistics,sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
data=json.loads((root/'results.json').read_bytes())
ref=data['runs'][0]['sha256']
def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,detail):
    if not ok:raise SystemExit(detail)
def verify(path):
    status=json.loads((path/'status.json').read_bytes())
    require(status['settings']==data['settings'] and status['prompt']==data['prompt'],'different workload')
    require(len(status['layers'])==640 and status.get('finished'),'incomplete')
    for k,expected in ref.items():
        if k=='mp4': actual=digest(path/'clip.mp4')
        else:
            # The worker saves a single contiguous tensor, with one safetensors header.
            with (path/(k+'.safetensors')).open('rb') as f:
                n=int.from_bytes(f.read(8),'little')
                require(n<=1<<20,'unexpected header')
                header=json.loads(f.read(n))
                require(set(header)=={k} and header[k]['data_offsets'][0]==0,'invalid layout')
                h=hashlib.sha256()
                for b in iter(lambda:f.read(8<<20),b''):h.update(b)
                actual=h.hexdigest()
            require(actual==status[k]['sha256'],k+' differs from local log')
        print(k,actual,'MATCH' if actual==expected else 'DIFF')
        if actual!=expected:diffs.append(k)
    print('Seconds',round(status['finished'],3))
if __name__=='__main__':
    diffs=[]
    require(digest(root/'sample.mp4')==ref['mp4'],'sample MP4 mismatch')
    for row in data['runs']:
        require(row['sha256']==ref and len(row['steps'])==16,row['id'])
    singles=json.loads((root/'single-gpu.json').read_bytes())
    for name,row in singles.items():
        require(row['sha256']==ref and len(row['steps'])==16,name)
        for k in ('swap','torch','io_mib','devices','sampling_threads','attention_impl','expert_combine'):
            require(row[k]==singles['opt'][k],k)
        require(0 <= row['sampling_seconds']-sum(row['steps']) < 10,name)
        require(row['finished']>row['sampling_seconds']>0,name)
        if 'replica' in row:
            require(row['replica']['used']*(32<<20)==row['replica_used_bytes']<=row['D_exact'],name)
        print(name, round(row['finished'],3),'s')
    times=[x['seconds'] for x in data['runs'] if x['variant']=='split7']
    print('Original split7 trials',times,'median',statistics.median(times))
    dual=json.loads((root/'split7-storage.json').read_bytes())
    require(dual['workload']==data['settings'] and dual['shared']['attention_heads']==[32,32],'dual workload')
    require(len(dual['runs'])==len({r['id'] for r in dual['runs']})==6,'expected six distinct dual trials')
    for mode in ('stripe','bounded'):
        rows=[r for r in dual['runs'] if r['mode']==mode]
        require(len(rows)==3,mode)
        for r in rows:
            name=r['id']
            require(r['hashes']==ref and len(r['steps'])==16 and min(r['steps'])>0,name)
            require(0<=r['sampling_seconds']-sum(r['steps'])<10 and r['finished']>r['sampling_seconds'],name)
            if mode=='stripe':
                require(any(x['id']==name and x['variant']=='split7' and x['steps']==r['steps'] and
                            x['seconds']==r['finished'] for x in data['runs']),name)
            else:
                require(r['replica']['used']*(32<<20)==r['replica_used_bytes']<=r['D_exact'],name)
                require(len(r['late_per_step'])==16 and sum(r['late_per_step'])==r['replica']['late'],name)
        median=statistics.median(r['finished'] for r in rows)
        print(mode, 'median', round(median,3), 'vs one GPU and one SSD', round(100*(1-median/singles['opt']['finished']),1),'% less time')
    print('Sample and archived hash records agree. Full tensor files stay local.')
    for arg in sys.argv[1:]:verify(Path(arg))
    if diffs:raise SystemExit('Different from published machine: '+','.join(diffs))
