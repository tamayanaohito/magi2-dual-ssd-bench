"""Optional ordered FP32 combine, only for the pinned MAGI-2 W4A8 top-8 code.
The inverse permutation maps every source row to its 8 sorted expert results.
No concurrent writes, no skipping or approximation. Only changes this process.
"""
import torch,triton,triton.language as tl,inspect,textwrap
@triton.jit
def _reduce8(rows,idx,weights,out,stride:tl.constexpr,D:tl.constexpr):
 t=tl.program_id(0)
 c=tl.arange(0,D)
 acc=tl.full([D],0.,tl.float32)
 for i in tl.static_range(8):
  j=tl.load(idx+t*8+i)
  val=tl.load(rows+j*D+c).to(tl.float32)
  factor=tl.load(weights+j).to(tl.float32)
  acc+=val*factor
 tl.store(out+t*stride+c,acc)
def combine(rows,order,weights,out):
 assert rows.is_contiguous() and weights.is_contiguous() and order.is_contiguous()
 assert rows.shape==(out.size(0)*8,512) and out.stride(1)==1 and order.numel()==rows.size(0)==weights.numel()
 inv=torch.empty_like(order)
 inv.scatter_(0,order,torch.arange(order.numel(),device=order.device))
 with torch.cuda.device(rows.device):
  _reduce8[(out.size(0),)](rows,inv,weights,out,out.stride(0),512,num_warps=4)
def check():
 torch.manual_seed(29)
 for dev in range(torch.cuda.device_count()):
  device=torch.device('cuda',dev)
  n=371
  order=torch.randperm(n*8,device=device)
  w=torch.rand(n*8,device=device)
  x=torch.randn(n*8,512,device=device,dtype=torch.bfloat16)
  y=torch.zeros(n,4,512,device=device)
  combine(x,order,w,y[:,1])
  ref=(x.float()*w[:,None])[torch.argsort(order)].view(n,8,512).sum(1)
  print('ordered max abs vs FP32',dev,float((ref-y[:,1]).abs().max()))
  assert torch.allclose(ref,y[:,1],rtol=1e-5,atol=2e-6) and not y[:,0].count_nonzero()
def install(ops):
 cls=ops.StreamingMagi2Wrapper
 source=textwrap.dedent(inspect.getsource(cls._load_layer))
 parts=[
 ('head_routing[h] = (tokens, weights, head_x, head_x_rot, counts)','head_routing[h] = (tokens, weights, head_x, head_x_rot, counts, order)'),
 ('tokens, weights, head_x, head_x_rot, all_counts = head_routing[h]','tokens, weights, head_x, head_x_rot, all_counts, permutation = head_routing[h]')]
 needle='out[:, h].index_add_(0, sub_toks, sub_outputs.float() * sub_wts[:, None])'
 pad=' '*next(line.index(needle) for line in source.splitlines() if needle in line)
 parts.append((needle,('\n'+pad).join([
  'if sub_tokens_n == permutation.numel():',
  '    pc1_combine(sub_outputs,permutation,weights,out[:, h])',
  'else:',
  '    if tok_offset == 0: ordered_rows = sub_outputs.new_empty((permutation.numel(),d))',
  '    ordered_rows[tok_offset:tok_offset+sub_tokens_n].copy_(sub_outputs)',
  '    if tok_offset+sub_tokens_n == permutation.numel():',
  '        pc1_combine(ordered_rows,permutation,weights,out[:, h])',
  '        del ordered_rows'])))
 for old,new in parts:
  assert source.count(old)==1,old
  source=source.replace(old,new)
 ns={}
 ops.pc1_combine=combine
 exec(compile(source,'<MAGI-2 fixed reduction>','exec'),vars(ops),ns)
 cls._load_layer=ns['_load_layer']
