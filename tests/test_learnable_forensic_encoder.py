import torch
from research_tools.xyz_pilot.learnable_forensic_encoder import ConstrainedResidual,StatisticalPool,region_loss,Readout,region_map,Window

def test_constraint_gradient_and_constant():
 for k in [3,5,7]:
  m=ConstrainedResidual(k);ker=m.kernel()
  torch.testing.assert_close(ker[:,:,k//2,k//2],-torch.ones_like(ker[:,:,k//2,k//2]))
  torch.testing.assert_close(ker.sum((2,3)),torch.zeros_like(ker.sum((2,3))),atol=1e-6,rtol=0)
  assert m(torch.ones(1,3,15,19)).abs().max()<1e-5
  m(torch.randn(1,3,15,19)).square().mean().backward();assert torch.isfinite(m.weight.grad).all() and m.weight.grad.norm()>0

def test_masked_statistics_and_soft_border():
 p=StatisticalPool();h=torch.ones(1,128,15,15)
 rel,w,valid=p(h);assert rel.shape==(1,4,256)
 assert valid.sum()==225 and valid.sum(2).flatten().tolist()==[196,14,14,1]
 torch.testing.assert_close(w.sum(2),torch.ones_like(w.sum(2)))
 assert (w.masked_select(~valid.expand_as(w))==0).all()
 target=torch.zeros(1,15,15,dtype=torch.bool);target[:,-1,-1]=1
 z=torch.zeros(1,4,requires_grad=True);region_loss(z,target).backward()
 assert z.grad[0,-1]<0 and z.grad[0,0]>0
 mapped=region_map(torch.arange(4.).reshape(1,4,1),(15,15));assert mapped[0,0,-1,-1]==3

def test_window_padding_gradient_and_readout_initialization():
 for shift in [0,1]:
  m=Window(shift);x=torch.randn(1,256,9,13,requires_grad=True);y=m(x);assert y.shape==x.shape and torch.isfinite(y).all();y.square().mean().backward();assert torch.isfinite(x.grad).all()
 a=torch.randn(1,15,15);f=torch.randn_like(a);r=torch.randn(1,4,256)
 for use in [False,True]:
  m=Readout(use);torch.testing.assert_close(m(a,f,r),a,atol=0,rtol=0)
