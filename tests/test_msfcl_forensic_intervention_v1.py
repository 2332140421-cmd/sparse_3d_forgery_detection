import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_msfcl_forensic_intervention_v1 import permutation

def test_derangement_area_and_seed():
 area=np.minimum(14,240-np.arange(558)//31*14)*np.minimum(14,432-np.arange(558)%31*14)
 x=np.random.default_rng(9).normal(size=(3,558))
 for seed in [101,202,303]:
  p,g=permutation('drift_1',seed)
  np.testing.assert_array_equal(p,permutation('drift_1',seed)[0])
  assert np.all(area[p]==area) and sum(p!=np.arange(558))==557
  np.testing.assert_array_equal(np.sort(x[:,p],axis=1),np.sort(x,axis=1))
 assert not np.array_equal(permutation('drift_1',101)[0],permutation('drift_1',202)[0])
