"""Six bounded LFE ablations; original FULL modules and parameter names retained."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .learnable_forensic_encoder import ForensicEncoder,ConstrainedResidual,region_map
REGION=('NO_READ','NO_AUX','DENSE_ONLY')
BACKBONE=('FREE_STEM','SINGLE_SCALE','NO_WINDOW')
ARMS=('FULL',)+REGION+BACKBONE
class FreeResidual(ConstrainedResidual):
 def kernel(self):return self.weight
class NoMessageWindow(nn.Module):
 """Attention-zero equivalent: retained pointwise FFN commutes with window shifts."""
 def __init__(self,old):
  super().__init__();self.shift=old.shift;self.norm=old.norm;self.attention=old.attention;self.ffnorm=old.ffnorm;self.ff=old.ff
  self.norm.requires_grad_(False);self.attention.requires_grad_(False)
 def forward(self,x):
  y=x.permute(0,2,3,1);return (y+self.ff(self.ffnorm(y))).permute(0,3,1,2)
class AblationEncoder(ForensicEncoder):
 def __init__(self,arm):
  if arm not in ARMS:raise ValueError(arm)
  super().__init__();self.arm=arm;self.read_region=arm not in ('NO_READ','DENSE_ONLY');self.use_aux=arm not in ('NO_AUX','DENSE_ONLY');self._fixed_pixel=None
 def configure(self,seed):
  # Called after exact historical initialization loads; isolated random draws never affect training RNG.
  if self.arm=='FREE_STEM':
   for m in self.residual:
    effective=m.kernel().detach().clone();m.__class__=FreeResidual
    with torch.no_grad():m.weight.copy_(effective)
  elif self.arm=='SINGLE_SCALE':
   for i in [0,2]:
    with torch.random.fork_rng(devices=[]):
     torch.manual_seed(seed+100+i);self.residual[i]=ConstrainedResidual(5)
  elif self.arm=='NO_WINDOW':self.windows=nn.ModuleList(NoMessageWindow(m) for m in self.windows)
  if not self.use_aux:self.region.requires_grad_(False)
  if not self.read_region and not self.use_aux:self.pool.requires_grad_(False)
  return self
 def forward(self,x):
  if self.read_region:return super().forward(x)
  a=self.stage1(self.stem(torch.cat([m(x) for m in self.residual],1)));b=self.stage2(self.down2(a));c=self.stage3(self.down3(b))
  for layer in self.windows:c=checkpoint(layer,c,use_reentrant=False) if self.training and torch.is_grad_enabled() else layer(c)
  h=self.dense(torch.cat([a,F.interpolate(b,a.shape[-2:],mode='bilinear',align_corners=False),F.interpolate(c,a.shape[-2:],mode='bilinear',align_corners=False)],1))
  if self.use_aux:rel,w,valid=self.pool(h);region=self.region(rel).squeeze(-1)
  else:
   with torch.no_grad():rel,w,valid=self.pool(h.detach());region=self.region(rel).squeeze(-1)
  # No region-specific bias/projection/normalization may cross this zero boundary.
  logits=self.pixel(torch.cat([h,h.new_zeros(len(x),256,*h.shape[-2:])],1))[:,0]
  return dict(logits=logits,H=h,F_rel=rel,region_logits=region,confidence=region.sigmoid(),weights=w,valid=valid)
 def before_step(self):
  if not self.read_region and self._fixed_pixel is None:self._fixed_pixel=self.pixel[0].weight[:,128:].detach().clone()
 def after_step(self):
  # Preserve inactive input slices against AdamW decay; their gradient and moments are zero.
  if not self.read_region:
   with torch.no_grad():self.pixel[0].weight[:,128:].copy_(self._fixed_pixel)
 def counts(self):
  registered=sum(p.numel() for p in self.parameters());trainable=sum(p.numel() for p in self.parameters() if p.requires_grad);inactive_slice=0 if self.read_region else self.pixel[0].weight[:,128:].numel()
  return dict(registered=registered,optimizer_trainable=trainable,inactive_pixel_slice=inactive_slice,active_element_upper_bound=trainable-inactive_slice-(0 if self.arm=='FREE_STEM' else 36),constrained_unused_center_parameters=0 if self.arm=='FREE_STEM' else 36,warning='active bound is not independent degrees of freedom; constrained kernels also remove each outer mean')
