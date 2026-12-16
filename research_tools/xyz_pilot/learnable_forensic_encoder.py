"""Single-frame RGB residual encoder and frozen-input complementarity readout."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

class ConstrainedResidual(nn.Module):
 def __init__(self,k,per_color=4):
  super().__init__();self.k=k
  self.weight=nn.Parameter(torch.randn(3*per_color,1,k,k)*.01)
  mask=torch.ones_like(self.weight);mask[:,:,k//2,k//2]=0
  self.register_buffer('outer',mask)
 def kernel(self):
  n=self.k*self.k-1
  w=self.weight*self.outer
  w=(w-w.sum((2,3),keepdim=True)/n)*self.outer+self.outer/n
  return w-(1-self.outer)
 def forward(self,x):return F.conv2d(F.pad(x,[self.k//2]*4,mode='reflect'),self.kernel(),groups=3)

class ResidualBlock(nn.Module):
 def __init__(self,c):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c),nn.GELU(),nn.Conv2d(c,c,3,padding=1),nn.GroupNorm(8,c))
 def forward(self,x):return F.gelu(x+self.net(x))

class Window(nn.Module):
 def __init__(self,shift):
  super().__init__();self.shift=shift;self.norm=nn.LayerNorm(256);self.attention=nn.MultiheadAttention(256,8,batch_first=True);self.ffnorm=nn.LayerNorm(256);self.ff=nn.Sequential(nn.Linear(256,1024),nn.GELU(),nn.Linear(1024,256))
 def forward(self,x):
  B,C,H,W=x.shape;ph=(-H)%8;pw=(-W)%8
  a=F.pad(x,(0,pw,0,ph)).permute(0,2,3,1);h,w=a.shape[1:3]
  yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing='ij')
  valid=(yy<H)&(xx<W)
  # Track original noncyclic shifted-window IDs to block wrap-around.
  if self.shift:
   a=torch.roll(a,(-4,-4),(1,2));valid=torch.roll(valid,(-4,-4),(0,1))
  partition=lambda a:a.reshape(h//8,8,w//8,8).permute(0,2,1,3).reshape(-1,64)
  mask=~partition(valid)
  attn=None
  if self.shift:
   region=torch.zeros((h,w),device=x.device,dtype=torch.long);n=0
   for sy in [slice(0,-8),slice(-8,-4),slice(-4,None)]:
    for sx in [slice(0,-8),slice(-8,-4),slice(-4,None)]:region[sy,sx]=n;n+=1
   ids=partition(region);attn=(ids[:,:,None]!=ids[:,None,:])
   attn=attn.repeat(B,1,1).repeat_interleave(8,0)
  z=a.reshape(B,h//8,8,w//8,8,C).permute(0,1,3,2,4,5).reshape(-1,64,C)
  norm=self.norm(z);out=self.attention(norm,norm,norm,key_padding_mask=mask.repeat(B,1),attn_mask=attn,need_weights=False)[0]
  out=torch.nan_to_num(out);z=z+out;z=z+self.ff(self.ffnorm(z))
  z=z.reshape(B,h//8,w//8,8,8,C).permute(0,1,3,2,4,5).reshape(B,h,w,C)
  if self.shift:z=torch.roll(z,(4,4),(1,2))
  return z[:,:H,:W].permute(0,3,1,2)

class StatisticalPool(nn.Module):
 def __init__(self):
  super().__init__();self.score=nn.Conv2d(128,128,1);self.project=nn.Sequential(nn.Linear(256,256),nn.LayerNorm(256))
 def forward(self,h):
  b,c,H,W=h.shape;pad=(0,(-W)%14,0,(-H)%14)
  values=F.unfold(F.pad(h,pad),14,stride=14).reshape(b,c,196,-1).float()
  scores=F.unfold(F.pad(self.score(h),pad),14,stride=14).reshape_as(values).float()
  valid=F.unfold(F.pad(torch.ones((b,1,H,W),device=h.device),pad),14,stride=14).reshape(b,1,196,-1).bool()
  weights=scores.masked_fill(~valid,-torch.inf).softmax(2)
  mu=(weights*values).sum(2);var=(weights*(values-mu[:,:,None])**2).sum(2)
  desc=self.project(torch.cat((mu,(var+1e-5).sqrt()),1).transpose(1,2))
  return desc,weights,valid

def region_map(v,hw):
 H,W=hw
 return v.transpose(1,2).reshape(len(v),v.shape[-1],(H+13)//14,(W+13)//14).repeat_interleave(14,2).repeat_interleave(14,3)[:,:,:H,:W]

class ForensicEncoder(nn.Module):
 def __init__(self):
  super().__init__();self.residual=nn.ModuleList(ConstrainedResidual(k) for k in [3,5,7])
  self.stem=nn.Sequential(nn.Conv2d(36,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU())
  self.stage1=nn.Sequential(*[ResidualBlock(64) for _ in range(2)])
  self.down2=nn.Conv2d(64,128,3,stride=2,padding=1);self.stage2=nn.Sequential(*[ResidualBlock(128) for _ in range(3)])
  self.down3=nn.Conv2d(128,256,3,stride=2,padding=1);self.stage3=nn.Sequential(*[ResidualBlock(256) for _ in range(3)])
  self.windows=nn.ModuleList(Window(i%2) for i in range(4))
  self.dense=nn.Sequential(nn.Conv2d(64+128+256,128,3,padding=1),nn.GroupNorm(8,128),nn.GELU())
  self.pool=StatisticalPool();self.region=nn.Linear(256,1)
  self.pixel=nn.Sequential(nn.Conv2d(128+256,128,3,padding=1),nn.GELU(),nn.Conv2d(128,1,1))
 def forward(self,x):
  a=self.stage1(self.stem(torch.cat([m(x) for m in self.residual],1)))
  b=self.stage2(self.down2(a));c=self.stage3(self.down3(b))
  for layer in self.windows:c=checkpoint(layer,c,use_reentrant=False) if self.training and torch.is_grad_enabled() else layer(c)
  h=self.dense(torch.cat([a,F.interpolate(b,a.shape[-2:],mode='bilinear',align_corners=False),F.interpolate(c,a.shape[-2:],mode='bilinear',align_corners=False)],1))
  rel,w,valid=self.pool(h)
  region=self.region(rel).squeeze(-1)
  logits=self.pixel(torch.cat([h,region_map(rel,x.shape[-2:])],1))[:,0]
  return dict(logits=logits,H=h,F_rel=rel,region_logits=region,confidence=region.sigmoid(),weights=w,valid=valid)

def region_loss(z,gt):
 b,H,W=gt.shape;pad=(0,(-W)%14,0,(-H)%14)
 total=F.unfold(F.pad(torch.ones_like(gt[:,None]),pad),14,stride=14).sum(1)
 pos=F.unfold(F.pad(gt[:,None].float(),pad),14,stride=14).sum(1)
 return (F.binary_cross_entropy_with_logits(z.float(),pos/total,reduction='none')*total).sum()/total.sum()

class Readout(nn.Module):
 def __init__(self,forensic):
  super().__init__();self.forensic=forensic;self.project=nn.Linear(256,16)
  self.net=nn.Sequential(nn.Conv2d(18,32,1),nn.GELU(),nn.Conv2d(32,1,1))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,a,f,rel):
  mapped=region_map(self.project(rel),a.shape[-2:])
  if not self.forensic:f=torch.zeros_like(f);mapped=torch.zeros_like(mapped)
  return a+self.net(torch.cat([a[:,None],f[:,None],mapped],1))[:,0]
