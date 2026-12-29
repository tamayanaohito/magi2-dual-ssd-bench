"""PC1 double-SSD / dual RTX 5090. One producer for disk and one for DMA.
Only the 16 whole heads of a streamed block are reordered in time. Consumption
always observes its transfer event and reuse always follows the last reader."""
import concurrent.futures as cf
import time,torch
import magi30parallel as base

pc,keys=base.pc,base.keys
variant=None

def configure(name):
    global variant
    variant=name
    assert name=='split7'

class Split(base.Split):
    ring=8
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.slots=[None]*self.ring
        self.transfer=cf.ThreadPoolExecutor(max_workers=1,thread_name_prefix='magi-h2d')
        self.kernel=base.compute
        self.chunk=self.pc1_rows
        if variant=='split7':
            from magi31 import TwoQueues
            self._io_pool=TwoQueues(self)
            self.stats['ram_jobs']=0
            self.pin_limit=24*pc.G
        self.stats.update(pass_rows=self.chunk,transfer_ring=self.ring,variant=variant,transfer_wait=0.)
    def _load_layer(self,idx):
        self.split_params=None
        # Keep split3's prefill order, host cache, residency rules, and VRAM layer handlers.
        pc.Mapped._load_layer(self,idx)
        if self.split_params is None:return
        li,gu,dn,g,d=self.split_params
        assert li==idx and 7<=idx<38
        ncache=7 if idx%3 else 6
        order=tuple(range(16))
        if variant=='split7':
            # After filling all host cache entries in their original order,
            # feed the RAM queue early. No cross-device moves or reductions.
            if self.stats['split_count']>=31:
                order=(0,1,10,11,2,3,4,5,12,13,6,7,8,9,14,15)
            assert sorted(order)==list(range(16)) and all(i%2==h%2 for i,h in enumerate(order))
        future={}
        def issue(i):
            s=i%self.depth
            future[i]=self._io_pool.submit(self._read_head,gu,dn,order[i],s,ncache,self.fences[s])
        for i in range(self.depth):issue(i)
        def stage(i):
            t=time.perf_counter()
            batch=future.pop(i).result()
            self.stats['cpu_stall']+=time.perf_counter()-t
            dev=i%2
            stream=self.streams[dev]
            slot=i%self.ring
            with torch.inference_mode(),torch.cuda.device(dev),torch.cuda.stream(stream):
                if self.slots[slot] is None:
                    self.slots[slot]=[torch.empty_like(batch[k],device=stream.device) for k in keys]
                for dst,k in zip(self.slots[slot],keys):
                    dst.copy_(batch[k],non_blocking=True)
                event=stream.record_event()
                self.fences[i%self.depth]=event
            if i+self.depth<16:issue(i+self.depth)
            return event
        ready={i:self.transfer.submit(stage,i) for i in range(self.ring)}
        if variant=='split7':
            self._prefetch_next_non_moe(idx+1)
        marks=self._layer_markers[idx]
        def meta(prefix,cb):
            marker=marks[prefix]
            assert self._BITS_BY_FORMAT[marker['format']]==4
            return cb,int(marker.get('group_size',16)),int(marker.get('convrot_groupsize',256))
        gu0,dn0=meta(gu,g),meta(dn,d)
        def run(x,probs,ids):
            assert x.shape[1:]==(16,512) and ids.shape[0]==16 and x.dtype==torch.bfloat16
            self.stats['split_count']+=1
            hist=torch.zeros((16,256),device=x.device,dtype=torch.long)
            flat=ids.reshape(16,-1)
            hist.scatter_add_(1,flat,torch.ones_like(flat))
            counts=hist.tolist()
            right=[v.to('cuda:1',non_blocking=True) for v in (x[:,8:].contiguous(),probs[8:],ids[8:],g,d)]
            xs=[x,right[0]];ps=[probs,right[1]];ii=[ids,right[2]]
            param=[(gu0,dn0),((right[3],*gu0[1:]),(right[4],*dn0[1:]))]
            outputs=[torch.empty((x.size(0),8,512),dtype=torch.float32,device=z.device) for z in xs]
            for i in range(16):
                dev=i%2;h=order[i]//2
                t=time.perf_counter()
                event=ready.pop(i).result()
                self.stats['transfer_wait']+=time.perf_counter()-t
                with torch.cuda.device(dev):
                    st=torch.cuda.current_stream(dev)
                    st.wait_event(event)
                    self.kernel(xs[dev][:,h],ii[dev][h],ps[dev][h],counts[h+8*dev],*param[dev],self.slots[i%self.ring],outputs[dev][:,h],self.chunk)
                    self.streams[dev].wait_stream(st)
                if i+self.ring<16:
                    ready[i+self.ring]=self.transfer.submit(stage,i+self.ring)
                if i==12:self._prefetch_next_non_moe(idx+1)
            assert not future and not ready
            with torch.cuda.device(1):
                back=outputs[1].to(x.dtype).to(x.device,non_blocking=True)
            return torch.cat((outputs[0].to(x.dtype),back),dim=1)
        self.model.block.layers[idx].mlp.moe_mlp._experts=run
    def close(self):
        if getattr(self,'transfer',None) is not None:
            self.transfer.shutdown(wait=True)
        super().close()
