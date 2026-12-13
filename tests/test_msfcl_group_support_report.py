"""Protect source-macro weighting and CSV booleans in the result report."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
spec=importlib.util.spec_from_file_location('summary',Path(__file__).parents[1]/'scripts/summarize_msfcl_group_support_v1.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class ReportTest(unittest.TestCase):
 def test_source_equal_not_row_pooled(self):
  rows=[dict(seed=17,source='a',value=1)]+[dict(seed=17,source='b',value=0)]*3
  self.assertEqual(m.source_mean(rows,'value'),.5)
 def test_two_seeds_equal(self):
  rows=[dict(seed=17,source='a',value=1),dict(seed=29,source='a',value=0),dict(seed=29,source='b',value=0)]
  self.assertEqual(m.source_mean(rows,'value'),.5)
 def test_false_is_not_truthy_string(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'a.csv';p.write_text('valid,score\nFalse,0.25\nTrue,0.5\n');r=m.read(p)
  self.assertIs(r[0]['valid'],False);self.assertEqual(r[0]['score'],.25)
if __name__=='__main__':unittest.main()
