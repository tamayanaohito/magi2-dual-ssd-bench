"""CPU and storage sensitivity with an unchanged W4A8 expert layer."""
import os,time,torch,ctypes as c,statistics,json,concurrent.futures as futures
from pathlib import Path
def snap():
 vals=[c.c_uint64() for _ in range(3)]
 assert c.windll.kernel32.GetSystemTimes(*(c.byref(v) for v in vals))
 b=c.create_string_buffer(64);c.c_ulong.from_buffer(b).value=64
 assert c.windll.kernel32.GlobalMemoryStatusEx(b)
 return [time.process_time(),*(x.value for x in vals),*(int.from_bytes(b[i:i+8],'little')/2**30 for i in (16,32))]
def diff(b,a,t):
 cpu,idl,kr,usr=[v-u for u,v in zip(b[:4],a[:4])]
 return dict(cores=cpu/t,total_cpu_pct=100*(1-idl/(kr+usr)),ram_free=a[4],commit_free=a[5])
