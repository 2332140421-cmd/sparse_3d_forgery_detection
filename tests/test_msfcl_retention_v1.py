import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_msfcl_retention_v1 import tiles,stats,FULL,sampling,metric

def test_layout_and_energy():
 x=np.random.default_rng(7).normal(size=(240,432))
 t=tiles(x)
 assert (t[30]==x[14:28,:14]).all() and FULL[-1]==525
 s=stats(t)
 np.testing.assert_allclose(s[:,6:].sum(1),s[:,1]**2,rtol=1e-6)
 assert (stats(np.ones_like(t))[:,4:]==0).all()
 x[238:]=np.nan;x[:,420:]=np.nan
 assert np.array_equal(tiles(x),t)

def test_pure_sampling_and_ties():
 y=np.arange(510)[None,:]%197
 a=np.concatenate(list(sampling({'clip':'x'},y,False)))
 assert set(y.ravel()[a])=={0,196}
 assert metric(np.array([1,0,0]),np.ones(3))['recall_005']==0
