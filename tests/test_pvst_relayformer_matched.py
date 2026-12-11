import random
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch
from research_tools.xyz_pilot import relayformer_matched as r


def test_sampling_without_replacement_and_tail():
    rows=[dict(id=str(i),source='shared',starts=[0,1,2],relay_masks={str(k):'' for k in range(7)}) for i in range(245)]
    first=r.sample_plan(rows,42,4)
    assert first==r.sample_plan(rows,42,4)
    assert first!=r.sample_plan(rows,43,4)
    assert [len(x) for x in r.updates(first[0]['items'])]==[8]*30+[5]
    for i in range(245):
        assert len({next(a['ids'][0] for a in ep['items'] if a['video']==i) for ep in first[:3]})==3
    assert first[2]['coverage']['unique']==245*7
    assert first[3]['coverage']['padding']==0


def test_threshold_ties_and_checkpoint_selection():
    # Two tied hardest negatives cannot be admitted under a one-negative budget.
    q=dict(z=np.array([[9,8,8,6,4,2]],np.float32),gt=np.array([[True,False,False,True,False,False]]))
    s=r.calibration_threshold([q],.25)
    assert s['threshold']==9 and s['FPR']==0 and s['recall']==.5
    assert r.selected_epoch([dict(epoch=e,macro={'AP':a}) for e,a in [(5,.5),(10,.8),(15,.8),(20,.7)]])==10


def test_roundtrip_optimizer_scheduler():
    def make():
        m=torch.nn.Linear(1,1)
        o=torch.optim.AdamW(m.parameters(),lr=1e-5)
        return m,o,torch.optim.lr_scheduler.LambdaLR(o,r.lr_multiplier)
    def step(m,o,s):
        o.zero_grad();m(torch.ones(1,1)).square().mean().backward();o.step();s.step()
    torch.manual_seed(41)
    m,o,s=make()
    for _ in range(31):step(m,o,s)
    with TemporaryDirectory() as d:
        f=Path(d)/'epoch_01.pt'
        r.atomic_torch(f,dict(model=m.state_dict(),optimizer=o.state_dict(),scheduler=s.state_dict(),next_sample=245))
        cp=torch.load(f,weights_only=True)
        n,p,q=make();n.load_state_dict(cp['model']);p.load_state_dict(cp['optimizer']);q.load_state_dict(cp['scheduler'])
        assert q.last_epoch==31 and cp['next_sample']==245
        step(m,o,s);step(n,p,q)
        assert o.param_groups[0]['lr']==p.param_groups[0]['lr']
        for a,b in zip(m.parameters(),n.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
