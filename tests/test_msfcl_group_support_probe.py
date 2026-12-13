"""Research-critical support, cohort, tie handling and matching tests (CPU only)."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('group_probe',Path(__file__).parents[1]/'scripts/diagnose_msfcl_group_support_v1.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class GroupSupportTest(unittest.TestCase):
 def test_reference_frame_equal_weight_and_self_exclusion(self):
  scores=np.arange(16,dtype=float)[None];stats,c=m.summarize_edges(scores,np.array([0]),np.repeat([0,1],8),np.array([0]),np.arange(16))
  self.assertEqual(stats[0,0],4.);self.assertEqual(stats[0,5],11.5)
  np.testing.assert_array_equal(c,[[7,8,1,False,False]])
 def test_empty_cross_reference_is_missing(self):
  stats,c=m.summarize_edges(np.arange(8,dtype=float)[None],np.array([0]),np.zeros(8,int),np.array([0]),np.arange(8))
  self.assertTrue(np.isnan(stats[0,5:]).all());self.assertEqual(c[0,4],1)
 def test_tied_scores_not_split_for_budget(self):
  r=m.operating(np.array([1,0,0,1]),np.array([3.,2.,2.,1.]),.5)
  self.assertEqual(r['fpr'],0);self.assertEqual(r['recall'],.5)
 def test_match_same_frame_priority_without_replacement(self):
  pairs=m.match_nearest(np.array([0,0,1,0]),np.array([0,1,0,2]),np.array([0.,.09,.01,0.]),np.array([1,0,0,1]))
  np.testing.assert_array_equal(pairs,[[0,1],[3,2]])
 def test_nested_feature_columns(self):
  self.assertEqual([len(m.columns(f'P{i}')) for i in range(4)],[1,1025,1035,1045])
  self.assertEqual([len(m.columns(f'P{i}_C')) for i in range(4)],[6,1030,1040,1050])
  self.assertEqual(m.columns('P0_C'),[0,1045,1046,1047,1048,1049])
if __name__=='__main__':unittest.main()
