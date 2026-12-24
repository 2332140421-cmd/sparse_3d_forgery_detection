import unittest,torch
from torch import nn
from research_tools.xyz_pilot.learnable_forensic_encoder import ForensicEncoder
from research_tools.xyz_pilot.lfe_ablation_model import AblationEncoder
from research_tools.xyz_pilot.lfe_rgb_model import RGBControl
class RGBTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2);torch.manual_seed(17);self.state=ForensicEncoder().state_dict()
 def test_stem_shared_and_random(self):
  m=RGBControl('RGB_STEM',self.state,17)
  for k,v in m.state_dict().items():
   if not k.startswith('residual.'):self.assertTrue(torch.equal(v,self.state[k]))
  self.assertGreater(sum(float(q.kernel().sum().abs()) for q in m.residual),0)
 def test_cnn_no_hidden_paths(self):
  m=RGBControl('RGB_CNN',self.state,17)
  self.assertFalse(any(isinstance(q,nn.MultiheadAttention) for q in m.modules()))
  self.assertFalse(any(k.startswith(('windows.','pool.','region.')) for k in m.state_dict()))
  self.assertEqual(m.pixel[0].in_channels,128);self.assertEqual(m.residual[0].groups,1)
  out=m(torch.randn(1,3,32,42));self.assertEqual(list(out['logits'].shape),[1,32,42]);out['logits'].mean().backward();self.assertGreater(float(m.residual[0].weight.grad.norm()),0)
 def test_cropped_pixel_equivalence(self):
  m=RGBControl('RGB_CNN',self.state,17);ref=ForensicEncoder();ref.load_state_dict(self.state);h=torch.randn(1,128,17,19)
  torch.testing.assert_close(m.pixel(h),ref.pixel(torch.cat([h,torch.zeros(1,256,17,19)],1)),rtol=1e-5,atol=1e-6)
 def test_fan_in_and_reproducibility(self):
  m=RGBControl('RGB_STEM',self.state,17);n=RGBControl('RGB_STEM',self.state,17)
  for q,r in zip(m.residual,n.residual):
   self.assertTrue(torch.equal(q.weight,r.weight));self.assertLessEqual(float(q.weight.abs().max()),1/q.k)
if __name__=='__main__':unittest.main()
