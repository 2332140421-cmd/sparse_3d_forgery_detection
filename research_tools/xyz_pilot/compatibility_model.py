"""Explicit symmetric spatial and temporal compatibility on native XY tokens."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

GRID = (18, 31)
WIDTH = 1024
INNER = 256
HEADS = 8

def grid_mask(mask):
    """Exclude the padding from the denominator of the partial edge tokens."""
    h, w = mask.shape[-2:]
    dh, dw = GRID[0]*14-h, GRID[1]*14-w
    def cells(x):
        return F.pad(x, (0,dw,0,dh)).reshape(-1,GRID[0],14,GRID[1],14).sum((2,4)).flatten(1)
    n = cells(mask.float())
    d = cells(torch.ones_like(mask[:1],dtype=torch.float32))
    return torch.where(n == 0, 0, torch.where(20*n >= 19*d, 1, -1))

def paired_loss(logits, labels):
    losses = [F.binary_cross_entropy_with_logits(logits[m].float(), labels[m].float())
              for m in (labels == 0, labels == 1) if m.any()]
    return torch.stack(losses).mean() if losses else logits.sum()*0

class Compatibility(nn.Module):
    """Symmetric sum/product scoring, factored to avoid an edge-feature tensor."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, INNER))
        self.bias = nn.Linear(INNER,1,bias=False)
        self.product = nn.Parameter(torch.ones(INNER))
        self.offset = nn.Parameter(torch.zeros(()))

    def encode(self, x):
        return self.embed(x)

    def forward(self, a, b, matrix=False):
        bias_a, bias_b = self.bias(a), self.bias(b)
        if matrix:
            product = (a*self.product) @ b.T
            shift = bias_a + bias_b.T
        else:
            product = ((a*self.product)*b).sum(-1)
            shift = bias_a.squeeze(-1)+bias_b.squeeze(-1)
        return product / INNER**.5 + shift + self.offset

class RelationRound(nn.Module):
    def __init__(self):
        super().__init__()
        self.space = Compatibility()
        self.time = Compatibility()
        self.context = Compatibility()
        self.select = nn.Linear(WIDTH,2*INNER)
        self.update = nn.Linear(2,WIDTH)

    def evidence(self, s, t, v, q, k, sr, tr, vr, confidence, ids, refs, trace=False):
        spatial = self.space(s,sr,True).float()
        temporal = (self.time(t,tr,True)+self.context(v,vr,True)).float()
        weights = (q @ k).float() / (INNER//HEADS)**.5
        weights.masked_fill_(ids[:,None] == refs, -torch.inf)
        safe = (ids[:,None] != refs).any(-1)
        weights = torch.where(safe[None,:,None], weights, torch.zeros_like(weights))
        alpha = weights.softmax(-1).mean(0)
        w = alpha * confidence * (ids[:,None] != refs)
        support = w.sum(-1)
        e = (w*spatial.neg().sigmoid()).sum(-1) / support.clamp_min(1e-6)
        f = (w*temporal.neg().sigmoid()).sum(-1) / support.clamp_min(1e-6)
        result=torch.stack((e,f,support),-1)
        return (result, spatial.sigmoid(), temporal.sigmoid(), alpha) if trace else result

    def forward(self, x, temporal, visual, confidence, refs, trace_ids=None):
        s, t, v = self.space.encode(x), self.time.encode(temporal), self.context.encode(visual)
        q,k = self.select(x).reshape(len(x),2,HEADS,INNER//HEADS).unbind(1)
        sr,tr,vr = s[refs],t[refs],v[refs]
        keys = k[refs].permute(1,2,0).contiguous()
        evidence=[]
        for start in range(0,len(x),512):
            stop=min(start+512,len(x))
            args=(s[start:stop],t[start:stop],v[start:stop],q[start:stop].transpose(0,1),
                  keys,sr,tr,vr,confidence[refs],torch.arange(start,stop,device=x.device),refs)
            evidence.append(checkpoint(self.evidence,*args,use_reentrant=False)
                            if self.training and torch.is_grad_enabled() else self.evidence(*args))
        evidence=torch.cat(evidence)
        state=x + self.update(evidence[:,:2])*evidence[:,2:].clamp(0,1).to(x.dtype)
        if trace_ids is not None:
            _, sp, tm, alpha=self.evidence(s[trace_ids],t[trace_ids],v[trace_ids],
                q[trace_ids].transpose(0,1),keys,sr,tr,vr,confidence[refs],trace_ids,refs,True)
            return state,evidence,(s,t,v),torch.stack((sp,tm,alpha),-1)
        return state,evidence,(s,t,v)

class Model(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head=head
        self.adapter=nn.Conv2d(1,WIDTH,1,bias=False)
        self.temporal_norm=nn.LayerNorm(WIDTH)
        self.temporal_qkv=nn.Linear(WIDTH,3*INNER)
        self.temporal_out=nn.Linear(INNER,WIDTH)
        self.time_embed=nn.Linear(2,WIDTH)
        self.rounds=nn.ModuleList(RelationRound() for _ in range(4))
        self.join=nn.Linear(3,WIDTH,bias=False)
        self.register_buffer('anchors',torch.tensor([3*31+4,3*31+11,3*31+19,3*31+26,
                                                      13*31+4,13*31+11,13*31+19,13*31+26]))

    def fuse(self, visual, noise):
        noise = F.pad(noise,(0,2,0,12))
        n = F.avg_pool2d(noise,14)
        count = F.avg_pool2d(F.pad(torch.ones_like(noise[:,:,:240,:432]),(0,2,0,12)),14)
        return visual + self.adapter(n/count)

    def temporal(self,x,ids):
        # The input contains only present frames; original indexing preserves gaps.
        time = (ids-ids[0]).float()/30
        gap=torch.diff(time,prepend=time[:1])
        inp=x.transpose(0,1)+self.time_embed(torch.stack((time,gap),-1))
        q,k,v=[y.reshape(x.shape[1],x.shape[0],HEADS,INNER//HEADS).transpose(1,2)
               for y in self.temporal_qkv(self.temporal_norm(inp)).chunk(3,-1)]
        y=F.scaled_dot_product_attention(q,k,v)
        return x+self.temporal_out(y.transpose(1,2).reshape(x.shape[1],x.shape[0],INNER)).transpose(0,1)

    def logits(self, x):
        return self.head(x.float(),target_size=(252,434))[:,0,:240,:432].float()

    def forward(self, visual, noise, ids, selected, use_relations, trace=False):
        fused=self.fuse(visual,noise)
        if visual.is_cuda and torch.is_autocast_enabled('cuda'):
            fused=fused.to(torch.get_autocast_dtype('cuda'))
        local=self.logits(fused[selected])
        if not use_relations:
            return local, local, None
        # Score the same local head on each reference frame without updating BN.
        before=self.head.training
        self.head.eval()
        try:
            with torch.no_grad():
                logits=torch.cat([self.logits(z) for z in fused.split(4)])
                prob=logits.sigmoid()
                conf=1-F.max_pool2d(prob[:,None],14,ceil_mode=True).flatten()
        finally:
            self.head.train(before)
        x=fused.permute(0,2,3,1).reshape(len(ids),558,WIDTH)
        temporal=self.temporal(x,ids).reshape(-1,WIDTH)
        visual=visual.permute(0,2,3,1).reshape(-1,WIDTH)
        x=x.reshape(-1,WIDTH)
        refs=(torch.arange(len(ids),device=x.device)[:,None]*558+self.anchors).flatten()
        trace_ids=selected[0]*558+torch.arange(558,device=x.device) if trace else None
        trace_values=[]
        for layer in self.rounds[:-1]:
            if self.training and torch.is_grad_enabled():
                def state_only(x, t, v, c, r, layer=layer):
                    return layer(x,t,v,c,r)[0]
                x=checkpoint(state_only,x,temporal,visual,conf,refs,use_reentrant=False)
            else:
                outputs=layer(x,temporal,visual,conf,refs,trace_ids)
                x=outputs[0]
                if trace:
                    trace_values.append(outputs[-1])
        layer=self.rounds[-1]
        args=(x,temporal,visual,conf,refs)
        outputs=(checkpoint(layer,*args,use_reentrant=False)
                 if self.training and torch.is_grad_enabled() else layer(*args,trace_ids))
        x,evidence,descriptors=outputs[:3]
        if trace:
            trace_values.append(outputs[-1])
        readout=(selected[:,None]*558+torch.arange(558,device=x.device)).flatten()
        joined=(x[readout]+self.join(evidence[readout])).reshape(-1,18,31,WIDTH).permute(0,3,1,2)
        final=self.logits(joined)
        bundle=(evidence,refs,descriptors)
        if trace:
            bundle+=(trace_ids,torch.stack(trace_values),conf[refs])
        return final,local,bundle

    def scores(self, descriptors, left, right):
        s,t,v=descriptors
        layer=self.rounds[-1]
        return layer.space(s[left],s[right]),layer.time(t[left],t[right])+layer.context(v[left],v[right])
