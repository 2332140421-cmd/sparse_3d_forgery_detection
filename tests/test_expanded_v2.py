import numpy as np

from research_tools.xyz_pilot.expanded_v2 import score


def test_missing_positive_and_threshold_are_explicit():
    z = np.array([[[2, -1], [0, -2]]],dtype=np.float32)
    gt = np.zeros(z.shape,dtype=bool)
    result,curve = score(z,gt,0.)
    assert np.isnan(result['AP']) and np.isnan(result['recall'])
    assert result['FPR'] == .5
    assert np.isnan(curve).all()
    gt[0,0,0]=True
    result,curve=score(z,gt,1.)
    assert result['AP']==1. and result['recall']==1.
    assert result['FPR']==0.
    assert (curve[1]==1.).all()
