"""Dedicated-machine test only. Never unloads or terminates existing applications."""
from pathlib import Path
import argparse, ctypes, datetime, json, msvcrt, os, shutil, subprocess, sys, time
work=Path(__file__).resolve().parent
def gpu():
    fields='index,uuid,memory.total,memory.used,utilization.gpu,temperature.gpu,name'
    lines=subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True,timeout=12)
    return {int(r[0]):r for r in ([s.strip() for s in v.split(',')] for v in lines.splitlines())}
def capacity():
    info=ctypes.create_string_buffer(64)
    ctypes.c_ulong.from_buffer(info).value=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(info):raise OSError('memory')
    return [int.from_bytes(info[i:i+8],'little')/2**30 for i in (16,32)]
def guard(devices,initial=False):
    if (work/'STOP').exists():raise SystemExit('STOP file present')
    mem=capacity()
    if min(mem)<(104 if initial else 6):raise SystemExit(f'free RAM / commit {mem}')
    cards=gpu()
    for index in devices:
        _,uid,total,used,busy,temp,name=cards[index]
        if '5090' not in name or int(total)<31000 or int(temp)>=85:raise SystemExit('unsupported GPU or excessive temperature')
        if initial and (int(used)>=1500 or int(busy)>7):raise SystemExit('GPU busy')
    return [cards[i][1] for i in devices]
def run():
    if not __debug__ or sys.platform!='win32':raise SystemExit('Windows Python with assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,nargs='+',required=True,help='one or two nvidia-smi indices')
    p.add_argument('--storage',choices=('single','stripe','bounded'),required=True)
    p.add_argument('--schedule',choices=('mapped','split7'),help='two GPUs only, defaults to split7')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if not 1<=len(args.gpu)<=2 or len(set(args.gpu))!=len(args.gpu):p.error('select one or two distinct GPUs')
    if args.schedule and len(args.gpu)!=2:p.error('schedule requires two GPUs')
    if not shutil.which('ffmpeg') or not (work/'dual/backend/rows.py').exists():p.error('install ffmpeg and prepare the engine first')
    if shutil.disk_usage(work).free < 10<<30:p.error('need >=10 GiB free in checkout')
    if args.storage in ('stripe','bounded'):
        sys.path.insert(0,str(work))
        import magi29stripe as reader
        for i in range(4,40):reader.meta(i)
    if not Path(os.environ['MAGI_MODELS']).is_dir():p.error('set MAGI_MODELS first')
    lock=open(work/'test.lock','a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    for _ in range(3):
        ids=guard(args.gpu,True)
        time.sleep(2)
    print('Preflight passed. Ensure no other workloads are scheduled.')
    if args.check:return
    tag=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+str(len(ids))+'gpu-'+args.storage
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(ids),CUDA_DEVICE_ORDER='PCI_BUS_ID',MAGI_GPUS=str(len(ids)),MAGI_STORAGE=args.storage,MAGI_GUARDED='yes',MAGI_SCHEDULE=args.schedule or 'split7')
    start=time.monotonic()
    child=subprocess.Popen([sys.executable,'-I','-B','-u',str(work/'worker.py'),tag],cwd=work,env=env)
    try:
        while child.poll() is None:
            if time.monotonic()-start>7200:raise TimeoutError
            if guard(args.gpu)!=ids:raise SystemExit('selected devices changed')
            time.sleep(3)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=20)
    if child.returncode:raise SystemExit(child.returncode)
    print(work/'runs'/tag)
    subprocess.run([sys.executable,'-I',str(work/'verify.py'),str(work/'runs'/tag)],check=True)
if __name__=='__main__':run()
