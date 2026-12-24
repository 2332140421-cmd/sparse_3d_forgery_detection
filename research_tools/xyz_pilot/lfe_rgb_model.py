"""Two bounded RGB controls; historical shared initialization is loaded before edits."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .lfe_ablation_model import AblationEncoder,FreeResidual

class RGBControl(AblationEncoder):
 def __init__(self,arm,state,seed):
  super().__init__('FULL');self.load_state_dict(state);self.arm=arm
  if arm not in ('RGB_STEM','RGB_CNN'):raise ValueError(arm)
  # Independent CPU stream. Constructor RNG is restored by the caller.
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(seed+8100)
   if arm=='RGB_STEM':
    for m in self.residual:
     m.__class__=FreeResidual
     nn.init.kaiming_uniform_(m.weight,a=math.sqrt(5))
   else:
    self.residual=nn.Sequential(nn.Conv2d(3,36,3,stride=1,padding=0,bias=False))
    nn.init.kaiming_uniform_(self.residual[0].weight,a=math.sqrt(5))
  if arm=='RGB_CNN':
   # Remove entire windows including FFN and norms, and all regional modules.
   del self.windows;del self.pool;del self.region
   old=self.pixel[0];new=nn.Conv2d(128,128,3,padding=1)
   with torch.no_grad():new.weight.copy_(old.weight[:,:128]);new.bias.copy_(old.bias)
   self.pixel[0]=new;self.use_aux=False
  self.read_region=True  # No disabled parameter slices remain in the cropped CNN.
 def forward(self,x):
  if self.arm=='RGB_STEM':return super().forward(x)
  y=self.residual(F.pad(x,[1]*4,mode='reflect'))
  a=self.stage1(self.stem(y));b=self.stage2(self.down2(a));c=self.stage3(self.down3(b))
  h=self.dense(torch.cat([a,F.interpolate(b,a.shape[-2:],mode='bilinear',align_corners=False),F.interpolate(c,a.shape[-2:],mode='bilinear',align_corners=False)],1))
  # Empty interface metadata only; no region computation, parameters, or loss.
  return dict(H=h,F_rel=h.new_empty(len(x),0,0),logits=self.pixel(h)[:,0])
 def counts(self):
  n=sum(p.numel() for p in self.parameters())
  return dict(registered=n,optimizer_trainable=n,inactive_pixel_slice=0,active_element_upper_bound=n)
