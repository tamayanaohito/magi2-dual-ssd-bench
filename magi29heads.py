"""Full dense GQA. Each group of 8 query heads uses one KV head."""
import torch
import magi29attn
def split(q,k,v,sinks,valid,groups=3):
 assert q.shape[1]==64 and k.shape[1]==v.shape[1]==8 and 0<groups<=4 and q.device.index==0
 # Put the cross-GPU transfer first. Keep intermediate slices alive on both devices.
 n=groups*8
 local=[obj[:,:count].contiguous() for obj,count in zip((q,k,v),(n,groups,groups))]
 args=[obj.to('cuda:1',non_blocking=True) for obj in local+[sinks[:n]]]
 with torch.cuda.device(1):
  part=magi29attn.attention(*args,valid)
 rest=magi29attn.attention(q[:,n:],k[:,groups:],v[:,groups:],sinks[n:],valid)
 return torch.cat([part.to(q.device,non_blocking=True),rest],dim=1)
