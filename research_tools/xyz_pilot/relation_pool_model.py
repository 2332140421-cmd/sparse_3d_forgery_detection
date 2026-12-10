"""Isolate whether partner means precede or follow a shared temporal encoder."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ARMS=('EARLY_POOL','LATE_POOL')
W,D,H=1024,256,8


def masked_mean(x,valid,dim):
    return (x*valid[...,None]).sum(dim)/valid.sum(dim).clamp_min(1)[...,None]


class TimeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(W)
        self.qkv=nn.Linear(W,3*D)
        self.out=nn.Linear(D,W)
        self.ff=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,1024),nn.GELU(),nn.Linear(1024,W))

    def forward(self,x,valid):
        b,t,_=x.shape
        def heads(y):return y.reshape(b,t,H,D//H).transpose(1,2).contiguous()
        q,k,v=map(heads,self.qkv(self.norm(x)).chunk(3,-1))
        safe=valid.clone()
        safe[:,0]|=~valid.any(-1)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=safe[:,None,None,:])
        x=x+self.out(y.transpose(1,2).reshape(b,t,D))
        return (x+self.ff(x))*valid[...,None]


class PoolOrder(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi=nn.Sequential(nn.Linear(2*W+5,256),nn.GELU(),nn.Linear(256,W))
        self.time=nn.Sequential(nn.Linear(1,64),nn.GELU(),nn.Linear(64,W))
        self.layers=nn.ModuleList(TimeLayer() for _ in range(4))
        self.back=nn.Linear(W,W,bias=False)

    def temporal(self,x,valid,ids):
        x=(x+self.time(((ids-ids[0]).float()/30)[:,None])[None])*valid[...,None]
        for layer in self.layers:x=layer(x,valid)
        return x

    def relations(self,g,xyz,coverage,i,j):
        delta=xyz[:,j]-xyz[:,i]
        x=torch.cat((g[:,i],g[:,j],delta,coverage[:,i,None],coverage[:,j,None]),-1)
        return self.phi(x).float().transpose(0,1)

    def group_states(self,g,xyz,coverage,ids,arm,identity=False):
        assert arm in ARMS
        n=g.shape[1]
        def run(x,v):
            return x*v[...,None] if identity else self.temporal(x,v,ids)
        outputs=[]
        # One query group per chunk; each chunk still sees every frame.
        for a in range(n):
            j=torch.arange(n,device=g.device);j=j[j!=a]
            i=torch.full_like(j,a)
            valid=((coverage[:,i]>0)&(coverage[:,j]>0)).T
            def chunk(g,xyz,coverage,i=i,j=j,valid=valid):
                r=self.relations(g,xyz,coverage,i,j)
                support=valid.any(0,keepdim=True)
                if arm==ARMS[0]:
                    return run(masked_mean(r,valid,0)[None],support)[0]
                return masked_mean(run(r,valid),valid,0)
            outputs.append(checkpoint(chunk,g,xyz,coverage,use_reentrant=False)
                           if self.training and torch.is_grad_enabled() else chunk(g,xyz,coverage))
        return torch.stack(outputs,1)

    def forward(self,blocks,inputs,ids,arm):
        member,g,xyz,coverage=inputs
        u=self.group_states(g,xyz,coverage,ids,arm)
        return blocks+.01*torch.bmm(member.to(u.dtype),self.back(u)).float()
