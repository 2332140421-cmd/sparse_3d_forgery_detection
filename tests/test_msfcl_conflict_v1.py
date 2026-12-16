from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_msfcl_conflict_v1 import FULL

def test_fixed_grid_distance_and_identity():
 assert len(FULL)==510 and len(set(FULL))==510
 rng=np.random.default_rng(7)
 g=rng.normal(size=(4,100))
 t=((g[0]-g[2])+(g[1]-g[3]))/2
 v=((g[0]-g[1])+(g[2]-g[3]))/2
 np.testing.assert_allclose(t-v,g[1]-g[2],atol=1e-14)
 blank=np.stack([g[0],g[1],g[0],g[1]])
 assert not (((blank[0]-blank[2])+(blank[1]-blank[3]))/2).any()
