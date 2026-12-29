"""Windows MAGI-2 path. The second SSD stores alternate aligned blocks of two large tensors."""
from pathlib import Path
import hashlib,time,shutil,os,json,sys,msvcrt,ctypes,threading,atexit
w=Path(__file__).resolve().parent
src=Path(os.environ['MAGI_MODELS']).resolve()/'diffusion_models/w4a8_sharded'
dest=Path(os.environ['MAGI_STRIPES']).resolve()
if src.drive==dest.drive or not dest.drive or dest==dest.parent:
 raise ValueError('Use a dedicated folder on a second physical SSD')
B=32<<20
assert __debug__
def name(i):return f'model-{i:05d}-of-00041.safetensors'
def layout(i):
 s=src/name(i)
 assert s.resolve()==s and 4<=i<=39
 with s.open('rb') as f:
  n=int.from_bytes(f.read(8),'little')
  assert 0<n<1024*1024
  h=json.loads(f.read(n))
 ranges=[]
 for typ,size in [('down',2<<30),('gate_up',4<<30)]:
  begin,end=h[f'block.layers.{i-2}.mlp.moe_mlp.W_{typ}.weight']['data_offsets']
  assert end-begin==size
  aligned=(8+n+begin)&~4095
  ranges.extend(range(aligned,aligned+size,B*2))
 assert len(set(ranges))==96 and max(ranges)+B<s.stat().st_size
 return ranges
def paths(i):
 return src/name(i),dest/(name(i)+'.even32'),Path(os.environ.get('MAGI_METADATA',dest/'metadata'))/(name(i)+'.json')
def fullhash(path):
 with path.open('rb',buffering=0) as f:return hashlib.file_digest(f,'sha256').hexdigest()
def meta(i):
 s,d,m=paths(i)
 assert d.resolve()==d and s.resolve()==s and m.resolve()==m
 j=json.loads(m.read_bytes())
 assert j['file']==s.name and j['base']==expected[s.name] and j['ranges']==layout(i)
 assert d.stat().st_size==96*B and j['stamp']==[p.stat().st_mtime_ns for p in (s,d)]
 return j
expected={Path(x['path']).name:x['digest'] for x in json.loads((w/'models.json').read_bytes()) if x['path'].startswith('diffusion_models/w4a8_sharded/')}
def build(i):
 s,d,m=paths(i)
 if m.exists():
  j=meta(i)
  assert fullhash(d)==j['sha256']
  return
 temp=d.with_suffix('.even32.partial')
 assert all(p.resolve()==p for p in (s,d,m,temp)) and not d.exists()
 assert not temp.exists() and shutil.disk_usage(dest).free>8*10**9+96*B
 start=s.stat().st_mtime_ns
 ranges=layout(i)
 check=hashlib.sha256()
 with s.open('rb',buffering=0) as f,temp.open('xb',buffering=0) as g:
  # Read the original through once, verifying the published full digest.
  orig=hashlib.sha256()
  def consume(n):
   while n:
    z=f.read(min(n,B))
    assert z
    orig.update(z);n-=len(z)
  for r in ranges:
   assert r>=f.tell()
   consume(r-f.tell())
   data=f.read(B)
   assert len(data)==B and g.write(data)==B
   orig.update(data);check.update(data)
  consume(s.stat().st_size-f.tell())
  assert orig.hexdigest()==expected[s.name]
  os.fsync(g.fileno())
 assert start==s.stat().st_mtime_ns and fullhash(temp)==check.hexdigest()
 temp.rename(d)
 j=dict(file=s.name,base=orig.hexdigest(),sha256=check.hexdigest(),ranges=ranges,stamp=[start,d.stat().st_mtime_ns])
 with m.open('x') as f:json.dump(j,f)
 meta(i)
 print(time.strftime('%T'),'verified C+D',i,d.stat().st_size,flush=True)
def stage():
 dest.mkdir(exist_ok=True,parents=True)
 Path(os.environ.get('MAGI_METADATA',dest/'metadata')).mkdir(exist_ok=True)
 with (dest/'build.lock').open('a+b') as lock:
  msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
  for i in range(4,40):build(i)
class Stripe:
 """Use the original worker pool and pinned destination, replace only mapped whole chunks."""
 def __init__(self,rd,ids,bounded=False):
  assert rd._ALIGN==4096 and rd._DIRECT_CHUNK==B and rd._DIRECT_THREADS==12
  assert fullhash(Path(rd.__file__)).upper()in ('82427F71A457646324DE7474DAE56E4BE91C6F41754D4D53015EB8DC6EE0B4FF','90662FC4FDD83B5CE3A09EE261589489083F3AFBD08E5CCBD4642182AF1DCD71')
  self.k=rd._load_win_kernel32()
  self.enabled=False
  self.tls=threading.local()
  self.handles=[]
  self.lock=threading.Lock()
  self.bytes=0
  self.maps={}
  self.holds=[]
  self.pool=None
  if bounded:
   from bounded import ReplicaPool
   self.pool=ReplicaPool(B)
  atexit.register(self.close)
  for i in ids:
   s,d,m=paths(i)
   j=meta(i)
   self.maps[s]=(d,{off:n*B for n,off in enumerate(j['ranges'])})
   self.holds.append(self.open(d))
   assert meta(i)==j
  original=rd._SingleSafetensors._prepare_direct_job
  def prepare(obj,offset,nbytes,dtype,elem_size,shape,aligned_buf):
   fin,jobs=original(obj,offset,nbytes,dtype,elem_size,shape,aligned_buf)
   if self.enabled and nbytes>=B and obj.path in self.maps:
    assert obj._win_direct and rd._DIRECT_CHUNK==B
    d,mapping=self.maps[obj.path]
    base=offset&~4095
    for idx in range(len(jobs)):
     off=base+idx*B
     if off in mapping and off+B<=offset+nbytes:
      # Reuse pread's buffer. fin retains it until all reads have completed.
      job=jobs[idx]
      a,b,begin,_,ptr,_=job.__defaults__
      assert b-a==B and a+begin==off
      def worker(file=d,at=mapping[off],target=ptr+a,primary=job):
       if self.pool:
        self.pool.routed(lambda scratch:self.read(file,at,scratch),target,primary)
       else:
        self.read(file,at,target)
      jobs[idx]=worker
     elif self.pool:
      jobs[idx]=lambda primary=jobs[idx]:self.pool.primary(primary)
   return fin,jobs
  rd._SingleSafetensors._prepare_direct_job=prepare
 def open(self,file):
  h=self.k.CreateFileW(str(file),0x80000000,1,None,3,0x20000000|0x10000000,None)
  if not h or h==ctypes.c_void_p(-1).value:raise OSError('stripe open '+str(file))
  with self.lock:self.handles.append(h)
  return h
 def read(self,file,at,target):
  if not hasattr(self.tls,'files'):self.tls.files={}
  handles=self.tls.files
  if file not in handles:handles[file]=self.open(file)
  h=ctypes.c_void_p(handles[file])
  if not self.k.SetFilePointerEx(h,ctypes.c_int64(at),None,0):raise OSError('D seek')
  got=ctypes.c_uint32()
  if not self.k.ReadFile(h,ctypes.c_void_p(target),ctypes.c_uint32(B),ctypes.byref(got),None) or got.value!=B:raise OSError('D read')
  with self.lock:self.bytes+=B
  return got.value
 def close(self):
  if self.pool:self.pool.close()
  for h in self.handles:self.k.CloseHandle(ctypes.c_void_p(h))
  self.handles.clear()
if __name__=='__main__':stage()
