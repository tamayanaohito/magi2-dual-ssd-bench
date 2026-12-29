"""Child of run.py only. Single fresh process per run, no H3 imports or API."""
from pathlib import Path
import importlib,os,json,sys,time,hashlib
work=Path(__file__).resolve().parent
sys.path.insert(0,str(work))
root=work
weights=Path(os.environ["MAGI_MODELS"]).resolve()
run=sys.argv[1]
tag=os.environ['MAGI_STORAGE']
paired=os.environ['MAGI_GPUS']=='2'
schedule=os.getenv('MAGI_SCHEDULE','split7')
assert schedule in ('mapped','split7')
assert tag in ('single','stripe','bounded')
pkg="dual"
if not __debug__ or os.environ.get('MAGI_GUARDED')!='yes':
 raise RuntimeError('Start via run.py with assertions enabled.')
os.environ.update(MAGI_PC1_DUAL=str(int(paired)),HF_HUB_OFFLINE='1',TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',TORCH_COMPILE_DISABLE='1')
t0=time.perf_counter()
import torch
import safetensors.torch as st
from dataclasses import asdict,replace
sys.path.insert(0,str(work))
import magi29io
cli=importlib.import_module(pkg+'.cli_test')
pl=cli.pipeline
rd=importlib.import_module(pkg+'.backend.pread_safetensors')
ops=importlib.import_module(pkg+'.backend.w4a8_ops')
code=cli.paths.find_magi2_code_dir()
pl.ensure_magi2_imports(code)
# The Windows torch build lacks native flash attention. Use the same full
# BF16 math and sink correction in every arm, including the C-only control.
import magi29attn
magi29attn.install(pkg)
if paired:
 import magi29heads
 tr=importlib.import_module(pkg+'.backend.native.transformer')
 tr.attention_with_sinks=lambda *args:magi29heads.split(*args,groups=4)
from shutil import which
assert which('ffmpeg')
assert rd._DIRECT_THREADS==12
rd._DIRECT_CHUNK=32<<20
swap=pl.SwapConfig(vram_preset='Manual',experts_per_batch=64,token_chunk=1024,prefetch=True,fast_grouped_mm=True,ram_cache_gb=92,vram_cache_gb=21,direct_io=True)
profile='v4'
resident_stats={}
row_size=32768
if paired:
 import magi29cache as pc
 assert pc.rd is rd
 ops=pc.ops
 profile='v4'
 base=pc.Mapped
 if schedule=='split7':
  import magi31pipe as fast
  fast.configure('split7')
  base=fast.Split
 class Tracked(base):
  pc1_rows=row_size
  def __init__(self,*args,**kw):
   super().__init__(*args,**kw)
   assert self.token_chunk==1024
   if schedule=='split7':
    self.token_chunk=8192
    self.stats['effective_ffn_chunk']=self.token_chunk
  expand_file_cache=True
  allow_extra=False
  def _load_moe_batch_cpu(self,*args,**kw):
   self.expanding=self.allow_extra
   if torch.get_num_threads()!=2:torch.set_num_threads(2)
   return super()._load_moe_batch_cpu(*args,**kw)
  def close(self):
   if not resident_stats and hasattr(self,'head_store'):resident_stats.update(self.report())
   return super().close()
 pl.StreamingMagi2Wrapper=Tracked
else:
 profile='v1'
 row_size=8192
 swap=replace(swap,ram_cache_gb=80,vram_cache_gb=14)
import magi29fixed
magi29fixed.install(ops)
import threading
io_lock=threading.Lock()
counts={'direct':0,'other':0}
def track(name,key):
 fn=getattr(rd._SingleSafetensors,name)
 def read(obj,offset,nbytes,*a,**kw):
  out=fn(obj,offset,nbytes,*a,**kw)
  with io_lock:counts[key]+=nbytes
  return out
 setattr(rd._SingleSafetensors,name,read)
track('_prepare_direct_job','direct')
track('_read_region','other')
drive=magi29io.start(weights.drive[0])
drive_d=lambda:None
pages_out=magi29io.raw(r'\Memory\Pages Output/sec')
stripe=None
if tag in ('stripe','bounded'):
 from magi29stripe import Stripe,dest
 drive_d=magi29io.start(dest.drive[0])
 stripe=Stripe(rd,range(4,40),bounded=tag=='bounded')
 stripe.enabled=True
settings=dict(width=896,height=512,seconds=5.,fps=12.5,steps=16,top_k=8,seed=12292026,cache_mode='Off (Exact)',batch_size=1,sampler_name='euler',scheduler='magi2_shifted',video_shift=7.,audio_shift=3.)
prompt="A continuous realistic coastal tracking shot. A small sailboat with a vivid red triangular sail crosses from left to right before a weathered white lighthouse on a rocky headland. The camera pans gently with the boat. Late afternoon light catches the waves, the sail billows and a narrow foamy wake trails behind. Natural location sound of soft surf and wind, no speech or music."
dst=work/'runs'/run
dst.mkdir(exist_ok=False,parents=True)
assert torch.cuda.device_count()==1+int(paired) and torch.cuda.current_device()==0
result=dict(variant='split7',run=run,optim='parallel MoE heads',tag=tag,prompt=prompt,swap=asdict(swap),settings=settings,io_mib=rd._DIRECT_CHUNK>>20,torch=torch.__version__,devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],layers=[])
result.update(effective_ffn_chunk=8192,profile=profile,primary_rows=row_size,io_steps=[],cache_stats=resident_stats,attention_impl="cuDNN dense BF16 GQA with FP32 LSE and learned sinks",expert_combine="ordered FP32 top8")
result.update(weight_sources='CD' if stripe else 'C',attention_heads=[32,32] if paired else [64])
if not paired:result.update(variant='opt',optim='single GPU',effective_ffn_chunk=1024)
elif schedule=='mapped':result.update(variant='stripe' if stripe else 'pair',optim='mapped',effective_ffn_chunk=1024)
def mark(stage):

 for i in range(torch.cuda.device_count()):torch.cuda.synchronize(i)
 result[stage]=time.perf_counter()-t0
 print(stage,result[stage],flush=True)
 (dst/'status.json').write_text(json.dumps(result,indent=1))
def save(key,v):
 t=v.detach().cpu().contiguous()
 assert torch.isfinite(t).all() and float(t.float().std())>0
 result[key]=dict(shape=list(t.shape),sha256=hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest())
 st.save_file({key:t},str(dst/(key+'.safetensors')))
def progress(cur,total,*a,**kw):
 if cur>len(result['layers']):
  result['layers'].append(round(time.perf_counter()-t0,4))
  if cur%40==0:
   if paired and profile=='v4' and cur==120:Tracked.allow_extra=True
   sample=dict(layer=cur,s=result['layers'][-1],C_read_counter=drive(),D_read_counter=drive_d(),D_exact=stripe.bytes if stripe else 0,cpu_mem=magi29cpu.snap(),**counts)
   sample['pages_out_counter']=pages_out()
   if stripe and stripe.pool:sample['replica']=stripe.pool.snapshot()
   result['io_steps'].append(sample)
   print('layers',cur,total,sample,flush=True)
   with (dst/'io.jsonl').open('a') as f:f.write(json.dumps(sample)+'\n')
mark('ready')
torch.manual_seed(settings['seed'])
with torch.inference_mode():
 cond=pl.encode_text(weights/'text_encoders/qwen3.5_27b_w4a8_int.safetensors',prompt,code,tokenizer_override=str(weights/'text_encoders/Qwen3.5-27B'))
 mark('encoded')
 save('condition',cond['text'])
 bundle=dict(model_path=weights/'diffusion_models/w4a8_sharded',code_dir=code,swap=swap)
 result['io_start']=dict(C_read_counter=drive(),D_read_counter=drive_d(),D_exact=0,**counts)
 import magi29cpu
 init_threads=torch.get_num_threads()
 try:
  if paired:torch.set_num_threads(2)
  result['sampling_threads']=torch.get_num_threads()
  if paired:assert result['sampling_threads']==2
  mark('sampling_start')
  before_cpu=magi29cpu.snap()
  samples=pl.sample_latents(bundle,cond,progress_cb=progress,**settings)
  mark('sampling_end')
  result['sampling_cpu']=magi29cpu.diff(before_cpu,magi29cpu.snap(),result['sampling_end']-result['sampling_start'])
 finally:
  if paired:torch.set_num_threads(init_threads)
 c1=drive()
 c0=result['io_start']['C_read_counter']
 d1=drive_d()
 d0=result['io_start']['D_read_counter']
 result.update(D_read_bytes=d1-d0 if d0 and d1 else None,D_exact=stripe.bytes if stripe else 0)
 if tag=='stripe':assert stripe.bytes>=36*96*(32<<20)
 if stripe and stripe.pool:
  result['replica']=stripe.pool.snapshot()
  result['replica_used_bytes']=result['replica']['used']*(32<<20)
  print('replica report',result['replica'],flush=True)
 result.update(io_bytes=counts.copy(),C_read_bytes=c1-c0 if c0 and c1 else None)
 readings=[dict(**result['io_start'],s=result['sampling_start'])]+result['io_steps']
 deltas=[]
 for step,(prev_row,row) in enumerate(zip(readings,readings[1:]),1):
  left,right=prev_row['C_read_counter'],row['C_read_counter']
  dl,dr=prev_row['D_read_counter'],row['D_read_counter']
  deltas.append(dict(step=step,seconds=row['s']-prev_row['s'],
                     drive_GB=(right-left)/1e9 if left and right else None,
                     D_GB=(dr-dl)/1e9 if dl and dr else None,
                     D_payload_GB=(row['D_exact']-prev_row['D_exact'])/1e9,
                     direct_GB=(row['direct']-prev_row['direct'])/1e9,
                     other_requests_GB=(row['other']-prev_row['other'])/1e9))
 (dst/'steps.json').write_text(json.dumps(deltas,indent=1))
 result['sampling_seconds']=result['sampling_end']-result['sampling_start']
 assert len(result['layers'])==640 and not ops._TRITON_FAILED_DEVICES and not sys.modules[pkg+'.backend.w4a8_ops']._TRITON_FAILED_DEVICES
 result['peaks_GiB']=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())]
 if paired:assert result['peaks_GiB'][1]>18
 for key in ['video_lat','audio_lat']:save(key,samples[key])
 mark('decode_begin')
 images,audio,fps=pl.decode_samples(samples,weights/'vae/turbo_vae',weights/'vae/ear_vae',tile_size=512,audio_stats_override=str(weights/'diffusion_models/audio_latent_stats.safetensors'))
 mark('decode_end')
 assert images.shape[1:3]==(512,896) and images.shape[0]>=60 and fps==settings['fps']
 save('rgb',images)
 save('pcm',audio['waveform'])
 result.update(fps=fps,rate=audio['sample_rate'])
 cli.save_mp4(images,audio,fps,dst/'clip.mp4')
 mark('finished')
 print('DONE',run)
