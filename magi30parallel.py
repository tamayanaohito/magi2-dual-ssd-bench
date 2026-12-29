"""PC1 exact W4A8 16-head streaming MoE. Run only in a separate guarded process."""
import time, torch
import magi29cache as pc, magi29fixed
ops=pc.ops
keys=('gu_q','gu_sr','gu_sc','dn_q','dn_sr','dn_sc')

def compute(x,ids,probs,hist,gu,dn,batch,out,limit):
    flat=ids.flatten()
    order=torch.argsort(flat,stable=True)
    tokens=order//8
    weights=probs.flatten()[order]
    rotated=ops.rotate_groups(x,gu[2]).contiguous()
    assert len(hist)==256 and sum(hist)==x.shape[0]*8 and x.shape[1]==512
    vals=x.new_empty((tokens.numel(),512))
    offset=0
    for start in range(0,256,64):
        counts=hist[start:start+64]
        n=sum(counts)
        if not n:continue
        # Preserve the original sequence of tile boundaries, including empty experts.
        active=[i for i,c in enumerate(counts) if c]
        if len(active)<64:
            index=torch.tensor(active,dtype=torch.long,pin_memory=True).to(x.device,non_blocking=True)
            counts=[counts[i] for i in active]
            b=[v[start:start+64].index_select(0,index) for v in batch]
        else:b=[v[start:start+64] for v in batch]
        up=ops._unpack_w4a8_rotated_triton(*b[:3],gu[0],group_size=gu[1])
        down=ops._unpack_w4a8_rotated_triton(*b[3:],dn[0],group_size=dn[1])
        for off in range(0,n,limit):
            end=min(n,off+limit)
            table=counts
            if n>limit:
                table=[];cursor=0
                for c in counts:
                    table.append(max(0,min(cursor+c,end)-max(cursor,off)))
                    cursor+=c
            tile,bm=ops._build_tile_table(table,x.device)
            sl=slice(offset+off,offset+end)
            rows=rotated.index_select(0,tokens[sl]).contiguous()
            pair=ops._grouped_mm_triton(rows,up,tile,bm)
            del rows
            hidden=ops._swiglu7_fast(pair)
            del pair
            rot=ops.rotate_groups(hidden,dn[2]).contiguous()
            del hidden
            vals[sl]=ops._grouped_mm_triton(rot,down,tile,bm)
            del rot,tile
        del up,down
        offset+=n
    assert offset==tokens.numel()
    magi29fixed.combine(vals,order,weights,out)

class Split(pc.Mapped):
    moe_aux=(2,3,4)
    pc1_rows=32768
    pin_limit=17*pc.G
    depth=7
    expand_file_cache=True
    allow_extra=False
    def primary_room(self):
        return len(self._layer_moe_vram)<2 and super().primary_room()
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.streams=[torch.cuda.Stream(device=i) for i in (0,1)]
        self.fences=[None]*self.depth
        self.fixed=[None]*self.depth
        self.slots=[None]*4
        self.stats.update(split_count=0,cpu_stall=0.)
    def _prefetch_next_head0(self,*args):pass
    def _ensure_pinned_stage(self,slot,ref_pack,count):
        if self.fixed[slot] is not None:
            assert count==256
            return self.fixed[slot]
        return super()._ensure_pinned_stage(slot,ref_pack,count)
    def _get_layer_moe_source(self,idx,gu,dn):
        p,g,d=super()._get_layer_moe_source(idx,gu,dn)
        if p is None:
            self.split_params=(idx,gu,dn,g,d)
        return p,g,d
    def _read_head(self,gu,dn,i,slot,ncache,wait):
        with torch.inference_mode():
            if wait is not None:wait.synchronize()
            h=(i//2)+8*(i%2)
            args=(gu,dn,None,h*256,(h+1)*256,slot)
            self.expanding=self.allow_extra
            if torch.get_num_threads()!=2:torch.set_num_threads(2)
            # Spread hits over all 31 streamed layers instead of exhausting RAM in layer order.
            if i>=16-ncache:
                stage=super()._load_moe_batch_cpu(*args)
                if not self._direct_stage[slot]:self.fixed[slot]=None
            else:
                stage=ops.StreamingMagi2Wrapper._load_moe_batch_cpu(self,*args)
                self.fixed[slot]=stage
                self.stats['disk_heads']+=1
            return stage
    def _load_layer(self,idx):
        self.split_params=None
        super()._load_layer(idx)
        if self.split_params is None:return
        li,gu,dn,g,d=self.split_params
        assert li==idx and 7<=idx<38
        ncache=7 if idx%3 else 6
        future={}
        def issue(i):
            s=i%self.depth
            future[i]=self._io_pool.submit(self._read_head,gu,dn,i,s,ncache,self.fences[s])
        for i in range(self.depth):issue(i)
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
            # One packed move in each direction. Both devices use identical reductions.
            right=[v.to('cuda:1',non_blocking=True) for v in (x[:,8:].contiguous(),probs[8:],ids[8:],g,d)]
            xs=[x,right[0]];ps=[probs,right[1]];ii=[ids,right[2]]
            param=[(gu0,dn0),((right[3],*gu0[1:]),(right[4],*dn0[1:]))]
            outputs=[torch.empty((x.size(0),8,512),dtype=torch.float32,device=z.device) for z in xs]
            ready={}
            def stage(i):
                t=time.perf_counter()
                batch=future.pop(i).result()
                self.stats['cpu_stall']+=time.perf_counter()-t
                dev=i%2
                stream=self.streams[dev]
                with torch.cuda.device(dev),torch.cuda.stream(stream):
                    slot=i%4
                    if self.slots[slot] is None:
                        self.slots[slot]=[torch.empty_like(batch[k],device=stream.device) for k in keys]
                    for dst,k in zip(self.slots[slot],keys):dst.copy_(batch[k],non_blocking=True)
                    event=stream.record_event()
                    self.fences[i%self.depth]=event
                    ready[i]=event
                if i+self.depth<16:issue(i+self.depth)
            for i in range(4):stage(i)
            for i in range(16):
                dev=i%2;h=i//2
                with torch.cuda.device(dev):
                    st=torch.cuda.current_stream(dev)
                    st.wait_event(ready.pop(i))
                    compute(xs[dev][:,h],ii[dev][h],ps[dev][h],counts[h+8*dev],*param[dev],self.slots[i%4],outputs[dev][:,h],self.pc1_rows)
                    self.streams[dev].wait_stream(st)
                if i+4<16:stage(i+4)
                if i==12:self._prefetch_next_non_moe(idx+1)
            assert not future
            with torch.cuda.device(1):
                back=outputs[1].to(x.dtype).to(x.device,non_blocking=True)
            return torch.cat((outputs[0].to(x.dtype),back),dim=1)
        self.model.block.layers[idx].mlp.moe_mlp._experts=run
    def close(self):
        if getattr(self,'_io_pool',None) is not None:self._io_pool.shutdown(wait=True)
        for i in (0,1):torch.cuda.synchronize(i)
        self.slots=[];self.fixed=[]
        super().close()
