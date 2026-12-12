"""Frozen A pixel readout, with independent zero-initialized feature increments."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .compatibility_model import Model, RelationRound, WIDTH, INNER


def zero_projection(in_features):
    layer = nn.Linear(in_features, WIDTH)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class CompatibilityV2(nn.Module):
    temporal = Model.temporal
    scores = Model.scores

    def __init__(self, base, relational):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.relational = relational
        self.forensic = nn.Linear(1, WIDTH, bias=False)
        self.local_projection = zero_projection(WIDTH)
        if relational:
            self.temporal_norm = nn.LayerNorm(WIDTH)
            self.temporal_qkv = nn.Linear(WIDTH, 3*INNER)
            self.temporal_out = nn.Linear(INNER, WIDTH)
            self.time_embed = nn.Linear(2, WIDTH)
            self.rounds = nn.ModuleList(RelationRound() for _ in range(4))
            self.relation_projection = zero_projection(WIDTH+3)
        self.register_buffer('anchors',torch.tensor([3*31+4,3*31+11,3*31+19,3*31+26,
                                                      13*31+4,13*31+11,13*31+19,13*31+26]))

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def features(self, blocks, noise, ids, references, selected, local=True, relation=True, trace=False):
        selected_blocks = blocks[selected]
        if not local and not relation:
            return selected_blocks,selected_blocks,None
        z = blocks+self.forensic(noise)
        delta = self.local_projection(z[selected]).float() if local else torch.zeros_like(selected_blocks)
        local_state = selected_blocks+delta
        info=dict(base=selected_blocks,local_delta=delta)
        if not self.relational or not relation:
            return local_state,local_state,info
        # The center feature of each fixed reference is decoded by the real A
        # head. As in V1, confidence only modulates reference support.
        with torch.no_grad():
            confidence = 1-self.base.pixel(torch.cat(
                (references,blocks[:,self.anchors]+self.local_projection(z[:,self.anchors]).float()
                 if local else blocks[:,self.anchors]),-1)).float().sigmoid().flatten()
        relation_input=z
        if blocks.is_cuda and torch.is_autocast_enabled('cuda'):
            relation_input=relation_input.to(torch.get_autocast_dtype('cuda'))
        temporal=self.temporal(relation_input,ids).reshape(-1,WIDTH)
        visual=blocks.to(relation_input.dtype).reshape(-1,WIDTH)
        state=relation_input.reshape(-1,WIDTH)
        refs=(torch.arange(len(ids),device=ids.device)[:,None]*558+self.anchors).flatten()
        flat=(selected[:,None]*558+torch.arange(558,device=ids.device)).flatten()
        query=flat[:558] if trace else None
        traces=[]
        for layer in self.rounds:
            args=(state,temporal,visual,confidence.new_zeros(len(state)).index_copy(0,refs,confidence),refs)
            if torch.is_grad_enabled() and self.training:
                outputs=checkpoint(layer,*args,use_reentrant=False)
            else:
                outputs=layer(*args,query)
            state,evidence,descriptors=outputs[:3]
            if trace:
                traces.append(outputs[-1])
        relation_delta=self.relation_projection(torch.cat((state[flat],evidence[flat]),-1)).float()
        relation_delta=relation_delta.reshape_as(local_state)
        info.update(relation_delta=relation_delta,evidence=evidence[flat].reshape(-1,558,3),
                    descriptors=descriptors,references=refs,confidence=confidence)
        if trace:
            info.update(trace=torch.stack(traces),queries=query)
        return local_state+relation_delta,local_state,info
