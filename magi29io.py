"""Raw bytes reported on C: by Windows. Includes other processes."""
import ctypes as c
class Raw(c.Structure):
 _fields_=[('status',c.c_uint32),('ft',c.c_uint32*2),('first',c.c_int64),('second',c.c_int64),('n',c.c_uint32)]
def start(letter='C'):
 assert len(letter)==1 and letter.isascii() and letter.isalpha()
 return raw(fr'\LogicalDisk({letter}:)\Disk Read Bytes/sec')
def raw(name):
 p=c.WinDLL('pdh')
 q=c.c_void_p()
 if p.PdhOpenQueryW(None,None,c.byref(q)):return lambda:None
 ctr=c.c_void_p()
 if p.PdhAddEnglishCounterW(q,name,None,c.byref(ctr)):return lambda:None
 def get():
  r=Raw()
  if p.PdhCollectQueryData(q) or p.PdhGetRawCounterValue(ctr,None,c.byref(r)) or r.status>1:return None
  return r.first
 return get
if __name__=='__main__':print(start()())
