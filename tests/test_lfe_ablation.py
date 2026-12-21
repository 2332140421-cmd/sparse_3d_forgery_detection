import unittest,copy
from unittest.mock import patch
import torch
from research_tools.xyz_pilot.learnable_forensic_encoder import ForensicEncoder,Window,region_loss
from research_tools.xyz_pilot.lfe_ablation_model import AblationEncoder,NoMessageWindow,ARMS
class AblationContracts(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2);torch.manual_seed(17);self.base=ForensicEncoder();self.state=copy.deepcopy(self.base.state_dict())
 def make(self,arm):
  m=AblationEncoder(arm);m.load_state_dict(self.state);return m.configure(17)
 def test_full_and_free_initial_parity(self):
  x=torch.rand(1,3,19,23)
  with torch.no_grad():
   ref=self.base.eval()(x)['logits'];torch.testing.assert_close(self.make('FULL').eval()(x)['logits'],ref,rtol=0,atol=0);torch.testing.assert_close(self.make('FREE_STEM').eval()(x)['logits'],ref,rtol=1e-4,atol=1e-4)
 def test_region_cut_and_gradients(self):
  x=torch.rand(1,3,18,22);gt=torch.rand(1,18,22)>.8
  for arm in ['NO_READ','NO_AUX','DENSE_ONLY']:
   m=self.make(arm);out=m(x);out['logits'].sum().backward();pool=[p.grad for p in m.pool.parameters()];self.assertEqual(any(g is not None and g.abs().sum()>0 for g in pool),arm=='NO_AUX')
   self.assertTrue(all(p.grad is None for p in m.region.parameters()));self.assertGreater(float(m.dense[0].weight.grad.norm()),0)
   if not m.read_region:self.assertEqual(float(m.pixel[0].weight.grad[:,128:].abs().max()),0)
   m.zero_grad(set_to_none=True)
   if m.use_aux:out=m(x);region_loss(out['region_logits'],gt).backward();self.assertGreater(float(m.dense[0].weight.grad.norm()),0)
 def test_decay_does_not_update_disabled_weights(self):
  m=self.make('DENSE_ONLY');opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.001,weight_decay=.1);old={k:v.clone() for k,v in m.state_dict().items()};m.before_step();m(torch.rand(1,3,17,21))['logits'].mean().backward();opt.step();m.after_step();torch.testing.assert_close(m.pixel[0].weight[:,128:],old['pixel.0.weight'][:,128:],rtol=0,atol=0)
  for k,v in m.state_dict().items():
   if k.startswith(('pool.','region.')):torch.testing.assert_close(v,old[k],rtol=0,atol=0)
 def test_no_window_matches_zero_attention_at_borders(self):
  for shift in [0,1]:
   w=Window(shift);n=NoMessageWindow(copy.deepcopy(w));x=torch.rand(2,256,7,11)
   def zero(q,k,v,**kw):return torch.zeros_like(q),None
   with patch.object(w.attention,'forward',side_effect=zero):reference=w(x)
   torch.testing.assert_close(n(x),reference,rtol=1e-6,atol=1e-6)
 def test_single_shared_and_kernel_constraints(self):
  m=self.make('SINGLE_SCALE');self.assertEqual([q.k for q in m.residual],[5,5,5]);torch.testing.assert_close(m.residual[1].weight,self.state['residual.1.weight'],rtol=0,atol=0)
  for key,v in m.state_dict().items():
   if not key.startswith(('residual.0.','residual.2.')):torch.testing.assert_close(v,self.state[key],rtol=0,atol=0)
  for layer in m.residual:torch.testing.assert_close(layer(torch.ones(1,3,19,23)),torch.zeros(1,12,19,23),rtol=0,atol=1e-6)

 def test_free_kernel_can_leave_constraint(self):
  m=self.make('FREE_STEM');layer=m.residual[0];opt=torch.optim.AdamW(layer.parameters(),lr=.001,weight_decay=.01);layer(torch.rand(1,3,17,21)).square().mean().backward();opt.step();self.assertGreater(float((layer.kernel()[:,:,1,1]+1).abs().max()),0)
 def test_factorial_contrasts_keep_seed_and_source(self):
  from research_tools.xyz_pilot.lfe_ablation_score import contrast_rows
  rr=[]
  for seed in [17,29]:
   for source in ['s1','s2']:
    for arm,value in [('FULL',.7),('NO_READ',.3),('NO_AUX',.4),('DENSE_ONLY',.1)]:rr.append(dict(seed=seed,source=source,scope='combined',system=arm,**{k:value for k in ['AP','IoU','FPR','recall','matched_recall']}))
  out=contrast_rows(rr,'region');self.assertEqual(len(out),24)
  for q in out:
   if q['contrast']=='FULL-DENSE_ONLY':self.assertAlmostEqual(q['IoU'],.6);self.assertTrue(q['primary'])
   if q['contrast']=='interaction':self.assertAlmostEqual(q['IoU'],.1);self.assertFalse(q['primary'])
if __name__=='__main__':unittest.main()
