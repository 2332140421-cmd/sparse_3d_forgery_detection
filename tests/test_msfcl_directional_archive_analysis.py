"""Research-critical archive mapping, proxy sampling and transition contracts."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
p=Path(__file__).parents[1]/'scripts/analyze_msfcl_directional_attribution_v1.py'
spec=importlib.util.spec_from_file_location('archive_attribution',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class ArchiveAnalysisTest(unittest.TestCase):
 def test_native_edge_and_mean(self):
  self.assertEqual(m.DEN.sum(),240*432);self.assertEqual(m.DEN[-1],24)
  a=np.full((1,240,432),3.,dtype=np.float32)
  np.testing.assert_array_equal(m.tile(a),np.full((1,558),3.))
 def test_proxy_sampling_and_original_direction(self):
  kinds=np.zeros((2,558),dtype=int);kinds[:,4]=1
  out=m.sample(kinds,np.array([0,3]));self.assertEqual(out.shape,(256,4))
  np.testing.assert_array_equal(out,m.sample(kinds,np.array([0,3])))
  for left,right,label,cross in out:
   self.assertNotEqual(left,right);self.assertEqual(left%558==4,False)
   self.assertEqual(right%558==4,not bool(label));self.assertEqual(left//558!=right//558,bool(cross))
 def test_pixel_transition_denominators(self):
  c=m.counts(np.array([-1.,1.,1.,-1.]),np.array([1.,-1.,-1.,1.]),np.array([1,1,0,0],bool),0.)
  self.assertEqual([c[x] for x in ['found','lost','removed','added']],[1,1,1,1])
  self.assertEqual(c['P'],2);self.assertEqual(c['N'],2)
if __name__=='__main__':unittest.main()
