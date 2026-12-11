import torch
from research_tools.xyz_pilot.compatibility_model import Compatibility, grid_mask, paired_loss


def test_partial_support_and_pair_objective():
    gt = torch.zeros((1, 240, 432), dtype=torch.bool)
    gt[:, -2:, -12:] = True
    gt[:, 0, 0] = True
    labels = grid_mask(gt)
    assert labels[0, -1].item() == 1
    assert labels[0, 0].item() == -1
    assert labels[0, 1].item() == 0
    logits = torch.tensor([0., 0., 2.], requires_grad=True)
    paired_loss(logits, torch.tensor([0, 0, 1])).backward()
    assert logits.grad[2] < 0 < logits.grad[0]
    torch.testing.assert_close(logits.grad[0], torch.tensor(.125))


def test_explicit_scores_are_symmetric_and_match_matrix_entries():
    torch.manual_seed(17)
    model = Compatibility()
    a = model.encode(torch.randn(3, 1024))
    b = model.encode(torch.randn(3, 1024))
    torch.testing.assert_close(model(a, b), model(b, a))
    torch.testing.assert_close(model(a, b), model(a, b, matrix=True).diag())
