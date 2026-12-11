"""Training-only normal region-pair prediction on the existing EARLY_POOL model."""
import torch
from torch import nn
from torch.nn import functional as F


def soft_groups(blocks, xyz, occupancy, queries, keys):
    scores = (keys(blocks) @ queries.T).float() / 512**.5
    weights = scores.softmax(1)
    g = torch.bmm(weights.transpose(1, 2).to(blocks.dtype), blocks)
    visible = weights * occupancy[..., None]
    coverage = visible.sum(1)
    positions = torch.bmm(visible.transpose(1, 2), xyz)
    return g, positions / coverage.clamp_min(1e-12)[..., None], coverage


def pairs(groups, device):
    ids = torch.arange(groups, device=device)
    return ids.expand(groups, -1)[~torch.eye(groups, dtype=torch.bool, device=device)].reshape(groups, -1)


def pair_geometry(xyz, partners):
    return xyz[:, partners] - xyz[:, :, None]


@torch.no_grad()
def target_change(prefix, held_out, ids, target_id, partners):
    """Use the same frozen slots on both sides, with a prefix-only scale."""
    g, xyz, coverage = (torch.cat((a, b)) for a, b in zip(prefix, held_out))
    offset = pair_geometry(xyz, partners)
    support = (coverage[:, :, None] > 0) & (coverage[:, partners] > 0)
    lengths = offset[:-1].norm(dim=-1)
    usable = lengths[support[:-1] & (lengths > 0)]
    gap = target_id - int(ids[-1])
    if gap <= 0:
        raise ValueError('Target must be later than all prefix observations')
    valid = support[-1] & support[-2]
    if not usable.numel():
        return offset.new_zeros((*partners.shape, 4)), torch.zeros_like(valid)
    scale = usable.median()
    visual_valid = g.norm(dim=-1) > 0
    valid &= (visual_valid[-2:, :, None] & visual_valid[-2:, partners]).all(0)
    similarity = F.cosine_similarity(g[-2:, :, None], g[-2:, partners], dim=-1)
    relation = torch.cat((similarity[..., None], offset[-2:] / scale), dim=-1)
    target = (relation[1] - relation[0]) / gap
    if not torch.isfinite(target[valid]).all():
        raise ValueError('Nonfinite target on supported pairs')
    return target, valid


class Quantiles(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1024 + 16 + 1, 12)

    def forward(self, state, partners, gap):
        partner = F.one_hot(partners, num_classes=16).to(state.dtype)
        target = state[:, None, :].expand(-1, partner.shape[1], -1)
        time = state.new_full((*partners.shape, 1), gap / 30)
        center, low, high = self.projection(torch.cat((target, partner, time), -1)).float().reshape(
            *partners.shape, 4, 3).unbind(-1)
        return torch.stack((center - F.softplus(low), center, center + F.softplus(high)), -1)


def normal_loss(pred, target, valid):
    if not valid.any():
        return pred.sum() * 0
    error = target[valid][..., None] - pred[valid]
    quantiles = pred.new_tensor((0.1, 0.5, 0.9))
    return torch.maximum(quantiles * error, (quantiles - 1) * error).mean()
