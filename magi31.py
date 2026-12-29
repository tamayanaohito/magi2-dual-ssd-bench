"""PC1 exact split3 extensions. Load only within a guarded standalone process."""
import concurrent.futures as cf
import torch
import magi30parallel as base
pc,ops=base.pc,base.ops
def configure(profile):
    global variant
    variant=profile

class TwoQueues:
    """Slot i%7 belongs to exactly one read until the producer has returned
    and its CUDA event has been recorded. Never grow the cache concurrently."""
    def __init__(self,owner):
        self.owner=owner
        self.disk=owner._io_pool
        self.ram=cf.ThreadPoolExecutor(max_workers=1,thread_name_prefix="magi-ram")
    def submit(self,fn,*args,**kw):
        host=self.owner
        if fn==host._read_head:
            gu,dn,i,s,ncache,event=args
            e=256*((i//2)+8*(i%2))
            key=(gu,dn,e,e+256)
            if (i>=16-ncache and host.fixed[s] is not None and
               (key in host.head_store or (key in host.mapped and key not in host.elastic))):
                host.stats['ram_jobs']+=1
                return self.ram.submit(fn,*args)
        return self.disk.submit(fn,*args,**kw)
    def shutdown(self,wait=True):
        self.ram.shutdown(wait=wait)
        self.disk.shutdown(wait=wait)

class Split(base.Split):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.stats.update(ram_jobs=0,variant=variant)
        self._io_pool=TwoQueues(self)
    def _load_layer(self,idx):
        super()._load_layer(idx)
        if self.split_params is not None:
            self._prefetch_next_non_moe(idx+1)
