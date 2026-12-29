"""Experiment limited to the 41-shard W4A8 build on this pair of GPUs."""
import os,sys,importlib.util,json,time,ctypes,threading
from pathlib import Path
import torch
from dual.backend import pread_safetensors as rd
from dual.backend import rows as ops
G=1<<30
HEAD=457703424
assert HEAD==int(6.8203125*G/16)
def available():
 b=ctypes.create_string_buffer(64)
 ctypes.c_ulong.from_buffer(b).value=64
 if not ctypes.windll.kernel32.GlobalMemoryStatusEx(b):raise OSError('memory state')
 return min(int.from_bytes(b[k:k+8],'little') for k in (16,32))
def room(i):
 return torch.cuda.mem_get_info(i)[0]+torch.cuda.memory_reserved(i)-torch.cuda.memory_allocated(i)
def meter(rd):
 counts=dict(direct=0,other=0)
 lock=threading.Lock()
 def wrap(name,key):
  fn=getattr(rd._SingleSafetensors,name)
  def read(obj,offset,nbytes,*a,**kw):
   out=fn(obj,offset,nbytes,*a,**kw)
   with lock:counts[key]+=nbytes
   return out
  setattr(rd._SingleSafetensors,name,read)
 wrap('_prepare_direct_job','direct')
 wrap('_read_region','other')
 return counts
class Resident(ops.StreamingMagi2Wrapper):
 pc1_rows=8192
 moe_aux=(2,3,4,5)
 remote_span=4
 aux_min_free=int(8.9*G)
 pin_limit=20*G
 reserve=14*G
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw)
  assert self.reader.has_direct_io and self.prefetch and self.fast_grouped_mm and self.device.type=='cuda'
  assert self.cache_mode=='Off (Exact)' and self.batch_size==1 and self.top_k_override==8
  self.head_store={}
  self.pinned_bytes=0
  self.stats={'disk_heads':0,'hits_pageable':0,'hits_pinned':0}
  self._ram_reserve_bytes=self.reserve
  self.skip_asus=False
  self.last_report=None
 def primary_room(self):
  if self.skip_asus:return False
  if room(0)<15*G or available()<self.reserve+8*G:
   self.skip_asus=True
   return False
  return True
 def _get_layer_moe_source(self,layer_idx,gu_prefix,dn_prefix):
  if layer_idx in self._remote_ids and layer_idx not in self._remote:
   if room(1)<self.aux_min_free or available()<self.reserve+8*G:
    self._remote_ids.remove(layer_idx)
    print('[cache] remote limit',layer_idx,flush=True)
   else:
    with torch.cuda.device(1):torch.cuda.empty_cache()
  return super()._get_layer_moe_source(layer_idx,gu_prefix,dn_prefix)
 def _load_moe_batch_cpu(self,gu_prefix,dn_prefix,pack,e0,e1,slot):
  assert pack is None and e1-e0==256 and e0%256==0
  key=(gu_prefix,dn_prefix,e0,e1)
  if key in self.head_store:
   items,pin=self.head_store[key]
   if pin:
    self.stats['hits_pinned']+=1
    return items
   self.stats['hits_pageable']+=1
   return super()._load_moe_batch_cpu(gu_prefix,dn_prefix,items,0,256,slot)
  self.stats['disk_heads']+=1
  stage=super()._load_moe_batch_cpu(gu_prefix,dn_prefix,None,e0,e1,slot)
  assert sum(ops._tensor_bytes(t) for t in stage.values())==HEAD
  remain=self.ram_cache_bytes-self._layer_moe_ram_bytes-self._layer_non_moe_cache_bytes
  if remain>=HEAD and available()>self.reserve+HEAD+G:
   pin=self.pinned_bytes+HEAD<=self.pin_limit
   if pin:
    # Remove ownership from the reusable slot. The views stay alive until the
    # final copy-stream sync, so DMA can safely access immutable cached bytes.
    self._direct_stage[slot]={}
    self.pinned_bytes+=HEAD
    items=stage
   else:
    items={}
    for k,t in stage.items():
     a=torch.empty(t.shape,dtype=t.dtype,device='cpu',pin_memory=False)
     ctypes.memmove(a.data_ptr(),t.data_ptr(),ops._tensor_bytes(t))
     items[k]=a
   self.head_store[key]=(items,pin)
   self._layer_moe_ram_bytes+=HEAD
  return stage
 def report(self):
  return dict(**self.stats,cache_heads=len(self.head_store),pin_GiB=self.pinned_bytes/G,
              host_GiB=(self._layer_moe_ram_bytes+self._layer_non_moe_cache_bytes)/G,
              primary=list(self._layer_moe_vram),aux=list(self._remote),free_GiB=available()/G,
              alloc_GiB=[torch.cuda.memory_allocated(i)/G for i in (0,1)],
              peak_GiB=[torch.cuda.max_memory_allocated(i)/G for i in (0,1)])
 def close(self):
  try:
   if hasattr(self,'head_store'):
    self.last_report=self.report()
    print('[cache]',self.last_report,flush=True)
   super().close()
  finally:
   if hasattr(self,'head_store'):self.head_store.clear()

def physical():
 b=ctypes.create_string_buffer(64)
 ctypes.c_ulong.from_buffer(b).value=64
 if not ctypes.windll.kernel32.GlobalMemoryStatusEx(b):raise OSError('memory state')
 return int.from_bytes(b[16:24],'little')

class Mapped(Resident):
 """Read-only file-backed cache past the private-commit limit. Evictable by Windows."""
 mapped_limit=60
 expand_file_cache=False
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw)
  self.mapped=set()
  self.elastic=set()
  self.expanding=False
  self.stats.update(mapped_first=0,mapped_reuse=0)
 def _load_moe_batch_cpu(self,gu_prefix,dn_prefix,pack,e0,e1,slot):
  key=(gu_prefix,dn_prefix,e0,e1)
  if self.expand_file_cache and self.expanding:
   # Use only reclaimable, clean file views for the additional capacity.
   # A skip never invalidates a transfer or frees a buffer held by CUDA.
   if key in self.elastic and (physical()<9.5*G or available()<9.25*G):
    self.stats['pressure_bypass']=self.stats.get('pressure_bypass',0)+1
    return ops.StreamingMagi2Wrapper._load_moe_batch_cpu(self,gu_prefix,dn_prefix,pack,e0,e1,slot)
  hit=key in self.mapped
  if not hit:
   grow=self.expand_file_cache and self.expanding
   can_map=(key not in self.head_store and pack is None and e1-e0==256 and
    len(self.mapped)<(90 if grow else self.mapped_limit) and
    ((physical()>10.5*G and available()>10*G) if grow else (physical()>17*G and available()<=self.reserve+G+HEAD)) and
    self.ram_cache_bytes-self._layer_moe_ram_bytes-self._layer_non_moe_cache_bytes>=HEAD)
   if not can_map:
    if grow and key not in self.head_store:
     return ops.StreamingMagi2Wrapper._load_moe_batch_cpu(self,gu_prefix,dn_prefix,pack,e0,e1,slot)
    return super()._load_moe_batch_cpu(gu_prefix,dn_prefix,pack,e0,e1,slot)
  with torch.inference_mode():
   items={}
   for name,prefix in [('gu',gu_prefix),('dn',dn_prefix)]:
    for short,suffix in [('q','weight'),('sr','weight_s_rel'),('sc','weight_s_channel')]:
     tensor=prefix+'.'+suffix
     assert self.reader._get_shard(tensor)._mm is not None
     items[name+'_'+short]=self.reader.read_slice0_range(tensor,e0,e1,device='cpu')
   assert sum(ops._tensor_bytes(t) for t in items.values())==HEAD
   stage=self._ensure_pinned_stage(slot,items,256)
   if not hit:
    # File-backed pages only. The OS may reclaim these pages under pressure.
    ranges=(ctypes.c_size_t*(2*len(items)))(*[v for t in items.values() for v in (t.data_ptr(),ops._tensor_bytes(t))])
    ctypes.windll.kernel32.PrefetchVirtualMemory(ctypes.c_void_p(-1),ctypes.c_size_t(len(items)),ranges,0)
    self.mapped.add(key)
    if grow:
     self.elastic.add(key)
     self.stats['extra_heads']=len(self.elastic)
    self._layer_moe_ram_bytes+=HEAD
   self.stats['mapped_reuse' if hit else 'mapped_first']+=1
   for k,t in items.items():
    stage[k].copy_(t)
   return stage
