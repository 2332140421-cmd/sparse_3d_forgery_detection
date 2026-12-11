import torch
from research_tools.xyz_pilot.normal_relation import Quantiles, normal_loss, pairs, target_change


def test_pairs_targets_and_gradient():
    torch.manual_seed(17)
    g, xyz = torch.randn(3, 16, 1024), torch.randn(3, 16, 3)
    coverage = torch.ones(3, 16)
    coverage[-1, 0] = 0
    prefix = (g[:2], xyz[:2], coverage[:2])
    partner = pairs(16, g.device)
    state = torch.randn(16, 1024, requires_grad=True)
    head = Quantiles()
    pred = head(state, partner, 2)
    target, valid = target_change(prefix, (g[2:], xyz[2:], coverage[2:]), [4, 5], 7, partner)
    moved, _ = target_change(prefix, (-g[2:], -xyz[2:], coverage[2:]), [4, 5], 7, partner)
    assert pred.shape == (16, 15, 4, 3)
    assert not valid[0].any() and valid.sum() == 15 * 14
    assert not target.requires_grad and not torch.equal(target, moved)
    torch.testing.assert_close(pred, head(state, partner, 2), rtol=0, atol=0)
    assert (pred[..., 1:] >= pred[..., :-1]).all()
    loss = normal_loss(pred, target, valid)
    loss.backward()
    assert torch.isfinite(state.grad).all() and state.grad.norm() > 0
    assert normal_loss(pred, target, torch.zeros_like(valid)) == 0
