"""Dense cuDNN GQA with the original learned per-head sink scaling."""
import torch
def attention(q,k,v,sinks,valid):
 if not valid:return torch.zeros_like(q)
 assert q.is_cuda and q.dtype==torch.bfloat16 and k.dtype==v.dtype==q.dtype
 qq,kk,vv=[a[:valid].transpose(0,1).unsqueeze(0).contiguous() for a in (q,k,v)]
 y,lse,*_=torch.ops.aten._scaled_dot_product_cudnn_attention(qq,kk,vv,None,True,0.,False,False,scale=q.size(-1)**-.5)
 assert lse.numel()==valid*q.size(1)
 weight=torch.sigmoid(lse.reshape(q.size(1),valid)-sinks.float().reshape(-1,1))
 out=(y[0].float()*weight[...,None]).transpose(0,1).to(q.dtype)
 return out if valid==q.size(0) else torch.cat((out,q.new_zeros((q.size(0)-valid,*q.shape[1:]))))
def install(pkg):
 import importlib
 tr=importlib.import_module(pkg+'.backend.native.transformer')
 tr.attention_with_sinks=attention
def check():
 torch.manual_seed(29)
 n=533
 q,k,v=(torch.randn(n+3,h,128,dtype=torch.bfloat16,device='cuda') for h in (64,8,8))
 sinks=torch.linspace(-2,12,64,device='cuda')
 y=attention(q,k,v,sinks,n)
 assert not y[n:].count_nonzero()
 z=q[:n].transpose(0,1).float()@k[:n].transpose(0,1).repeat_interleave(8,0).float().transpose(-1,-2)*128**-.5
 p=torch.cat((z,sinks[:,None,None].expand(-1,n,1)),dim=-1).softmax(-1)[:,:,:n]
 ref=(p@v[:n].transpose(0,1).repeat_interleave(8,0).float()).transpose(0,1)
 err=y[:n].float()-ref
 print('cuDNN vs FP32 with sinks:',float(err.norm()/ref.norm()),float(err.abs().max()))
 assert err.norm()/ref.norm()<.006 and err.abs().max()<.005
