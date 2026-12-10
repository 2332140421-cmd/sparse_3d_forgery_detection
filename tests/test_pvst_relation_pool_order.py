import torch

from research_tools.xyz_pilot.relation_pool_model import ARMS, PoolOrder


def test_identity_support_and_cross_frame():
    torch.manual_seed(17)
    model=PoolOrder().eval()
    g=torch.randn(4,3,1024)
    xyz=torch.randn(4,3,3)
    coverage=torch.tensor([[0.,0,0],[1.,1,0],[1.,1,1],[0.,1,0]])
    ids=torch.tensor([0,2,8,9])
    with torch.no_grad():
        a,b=[model.group_states(g,xyz,coverage,ids,arm,True) for arm in ARMS]
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        assert not a[[0,3]].any()
        move=g.clone();move[2,1]+=1
        for arm in ARMS:
            a=model.group_states(g,xyz,coverage,ids,arm)
            b=model.group_states(move,xyz,coverage,ids,arm)
            assert torch.isfinite(a).all() and not a[[0,3]].any()
            assert (a[1,0]-b[1,0]).abs().max()>0
