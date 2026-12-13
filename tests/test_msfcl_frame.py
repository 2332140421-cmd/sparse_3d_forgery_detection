import torch
from torch import nn
from research_tools.xyz_pilot.msfcl_frame import FrameMSFCL


def test_second_descriptor_is_frame_separable_and_active():
    base=nn.Module()
    base.pixel=nn.Linear(2048,1)
    model=FrameMSFCL(base,True).eval()
    x=torch.randn(2,558,1024)
    ids=torch.tensor([0,5])
    y=model.temporal(x,ids)
    other=x.clone();other[1]+=1
    torch.testing.assert_close(y[0],model.temporal(other,ids)[0],atol=0,rtol=0)
    torch.testing.assert_close(y[0],model.temporal(x[:1],ids[:1])[0],atol=1e-6,rtol=1e-6)
    y.square().mean().backward()
    assert model.temporal_qkv.weight.grad.norm()>0
    assert model.time_embed.weight.grad[:,0].norm()>0
    assert model.time_embed.weight.grad[:,1].norm()>0
