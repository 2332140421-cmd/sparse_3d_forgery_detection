import torch
from torch import nn
from research_tools.xyz_pilot.compatibility_v2_model import CompatibilityV2


def test_common_initialization_and_zero_residual_gradient():
    def create(compat):
        base = nn.Module()
        base.pixel = nn.Linear(2048,1)
        torch.manual_seed(17)
        return CompatibilityV2(base,compat).train()
    local,compat=create(False),create(True)
    for name in ('forensic','local_projection'):
        for key,value in getattr(local,name).state_dict().items():
            torch.testing.assert_close(value,getattr(compat,name).state_dict()[key],atol=0,rtol=0)
    assert not compat.base.training and all(not x.requires_grad for x in compat.base.parameters())
    x=torch.randn(1,558,1024)
    n=torch.randn(1,558,1)
    ids=idx=torch.tensor([0])
    output,_,_=local.features(x,n,ids,None,idx)
    torch.testing.assert_close(output,x,rtol=0,atol=0)
    local.base.pixel(torch.cat((x,output),-1)).square().mean().backward()
    assert local.local_projection.weight.grad.norm()>0
    assert local.forensic.weight.grad.count_nonzero()==0
    assert all(v.grad is None for v in local.base.parameters())
    assert compat.relation_projection.weight.count_nonzero()==0
    assert compat.relation_projection.bias.count_nonzero()==0
