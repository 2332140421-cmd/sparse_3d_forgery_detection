"""CPU supplementary source weighting and denominator contracts."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('supp',Path(__file__).parents[1]/'scripts/supplement_msfcl_directional_attribution_v1.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def row(source,clip,acc):
 return dict(seed=17,source=source,clip=clip,dE=1.,dU=-1.,G=2.,Gpositive=1.,accL=acc,accF=acc,acc_delta=0.,Q1=1.,Q2=0.,Q3=0.,Q4=0.,local_gap=1.,transition='correct_kept' if acc else 'wrong_kept')
class SupplementTest(unittest.TestCase):
 def test_source_macro_not_pair_micro(self):
  rs=[row('a','a',1)]+[row('b','b',0)]*3
  self.assertEqual(m.summarize(rs,rs,'pooled')['accL'],.25)
  self.assertEqual(m.summarize(rs,rs,'source_macro')['accL'],.5)
 def test_equal_clips_before_source(self):
  rs=[row('a','clip1',1)]+[row('a','clip2',0)]*3
  self.assertEqual(m.summarize(rs,rs,'source_macro')['accL'],.5)
 def test_zero_denominator_and_protection(self):
  r=dict(P=0,N=10,miss=0,found=0,tp=0,lost=0,fp=0,removed=0,tn=10,added=1,label='U');v=m.pixel([r])
  self.assertTrue(np.isnan(v['recovery']));self.assertEqual(v['normal_protection'],.9)
  self.assertEqual(v['final_FPR'],.1);self.assertEqual(v['unique_U'],1)
if __name__=='__main__':unittest.main()
