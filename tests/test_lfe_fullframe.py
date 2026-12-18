"""Contracts for full-frame coverage, loss weighting, reuse, and CPU summaries."""
import json,tempfile,unittest,warnings
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from research_tools.xyz_pilot import lfe_fullframe_run as r
from research_tools.xyz_pilot import lfe_fullframe_score as score
from research_tools.xyz_pilot.learnable_forensic_encoder import StatisticalPool,Readout,region_loss
class FullframeTests(unittest.TestCase):
 def test_real_sized_plan_and_tail(self):
  data=[dict(source=str(i%237),clip=str(i%245)) for i in range(19394)]
  a=r.mixed_plan(data,1);b=r.mixed_plan(data,1)
  self.assertEqual(a,b);self.assertEqual(len(a['batches']),2425);self.assertEqual(len(a['batches'][-1]),2)
  self.assertEqual(sorted(x for q in a['batches'] for x in q),list(range(19394)))
  self.assertNotEqual(a['batches'],r.mixed_plan(data,2)['batches'])
 def test_no_drop_when_no_diverse_source(self):
  data=[dict(source='same',clip='c') for i in range(19)];a=r.mixed_plan(data,1)
  self.assertEqual(a['coverage']['unique_frames'],19);self.assertEqual(a['coverage']['tail'],3);self.assertEqual(a['coverage']['source_count_distribution'],{1:3})
 def test_freeze_json_key_normalization(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'p.json';r.freeze(p,{1:{2:3}});r.freeze(p,{1:{2:3}})
   with self.assertRaises(AssertionError):r.freeze(p,{1:{2:4}})
 def test_batch_and_tail_loss_frame_equivalence(self):
  torch.manual_seed(8);z=torch.randn(2,15,17);gt=torch.rand(2,15,17)>.8;reg=torch.randn(2,4)
  joint=r.old.loss_module().pixel_terms(z,gt).sum()+.25*region_loss(reg,gt)
  separate=sum(r.old.loss_module().pixel_terms(z[i:i+1],gt[i:i+1]).sum()+.25*region_loss(reg[i:i+1],gt[i:i+1]) for i in range(2))/2
  torch.testing.assert_close(joint,separate,atol=1e-7,rtol=1e-7)
 def test_pool_independent_batch_and_valid_edges(self):
  torch.manual_seed(3);m=StatisticalPool().eval();h=torch.randn(2,128,15,17);a,w,v=m(h);b=torch.cat([m(q[None])[0] for q in h])
  torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6);self.assertEqual(int(v.sum()),2*15*17);torch.testing.assert_close(w.sum(2),torch.ones_like(w.sum(2)))
 def test_A_ONLY_all_forensic_inputs_masked(self):
  torch.manual_seed(3);h=Readout(False);h.net[-1].weight.data.normal_();z=torch.randn(1,14,14);f=torch.randn_like(z);rel=torch.randn(1,1,256)
  torch.testing.assert_close(h(z,f,rel),h(z,f*19,rel*0),atol=0,rtol=0)
 def test_evaluation_RNG_and_modes(self):
  m=torch.nn.Sequential(torch.nn.BatchNorm1d(2),torch.nn.Dropout());m.train();r.stream(3);before=r.rng();buf=m[0].running_mean.clone()
  with r.evaluation(m):torch.rand(2);m(torch.ones(2,2))
  self.assertTrue(torch.equal(before['cpu'],r.rng()['cpu']));self.assertTrue(m.training);self.assertTrue(torch.equal(buf,m[0].running_mean))
 def test_grouped_ties(self):
  z=np.array([2.,2.,1.]);gt=np.array([True,False,True]);v,tp,fp=score.groups(z,gt)
  np.testing.assert_array_equal(v,[2.,1.]);np.testing.assert_array_equal(tp,[1,2]);np.testing.assert_array_equal(fp,[1,1])
 def test_optimal_global_IoU_source_macro(self):
  a=dict(source='a');b=dict(source='b');data=[(a,dict(z=np.array([[[2.,1.]]]),gt=np.array([[[True,False]]]))),(b,dict(z=np.array([[[0.,-1.]]]),gt=np.array([[[True,False]]])))]
  with patch.object(score,'packets',return_value=iter(data)):
   opt=score.optimal_iou(dict(sets={'calibration':[a,b]}),17,'x')
  self.assertEqual(opt['threshold'],0.);self.assertAlmostEqual(opt['calibration_IoU'],.75)
 def test_minimal_end_to_end_CPU_summary(self):
  from PIL import Image
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);dest=root/'new';prior=root/'prior';stable=root/'stable';dest.mkdir()
   z=np.array([[[2.,-1.],[-2.,-3.]]],dtype='float32');g=np.array([[[True,False],[False,False]]]);cfg=dict(sets={},updates=5,updates_per_epoch=1,epochs=5,supervised=40)
   mask=root/'mask.png';rgb=root/'rgb.png';Image.fromarray(g[0].astype('uint8')*255).save(mask);Image.fromarray(np.zeros((2,2,3),dtype='uint8')).save(rgb)
   for split,name in [('calibration','cal'),('old','D09'),('expanded','new')]:cfg['sets'][split]=[dict(source=name,clip=name,frames=[[0,str(rgb)]],targets={'0':str(mask)})]
   r.write(prior/'thresholds.csv',[dict(seed=s,arm=a,threshold=2.) for s in [17,29] for a in ['BASE_A','A_ONLY']])
   for s in [17,29]:
    r.save(dest/str(s)/'A_FORENSIC/complete.json',{'done':True});r.write(dest/str(s)/'A_FORENSIC/curve.csv',[dict(seconds=.01) for _ in range(735)])
    curve=[dict(frames=8,seconds=.1,allocated=1,reserved=2) for _ in range(5)];r.write(dest/str(s)/'encoder/curve.csv',curve)
    for step in [4,5]:r.write(dest/str(s)/f'encoder/observations/{step:05}/frames.csv',[dict(step=step,group=q,source='t',clip='t',AP=.5,IoU=.3,Dice=.4,FPR=.001,recall=.5,precision=.6,area=.1,seen=1,loss=1) for q in ['train64','cal_small','cal_full']])
    for a in score.SYSTEMS:
     for split in cfg['sets']:
      clip=cfg['sets'][split][0]['clip']
      if a=='HIST_FUSION':p=prior/str(s)/'predictions/A_FORENSIC'/split
      elif a=='STABILITY_FORENSIC':p=stable/f'W{s}/predictions'/split
      else:p=dest/str(s)/'predictions'/a/split
      p.mkdir(parents=True,exist_ok=True);np.savez(p/f'{clip}.npz',z=z,gt=g,frame=[0])
   with patch.object(r,'OUT',dest),patch.object(r,'PRIOR',prior),patch.object(r,'STABLE',stable),warnings.catch_warnings():
    warnings.simplefilter('ignore');score.summarize(cfg)
   self.assertEqual(r.read(dest/'complete.json')['status'],'COMPLETE');self.assertTrue((dest/'matched_macro.csv').exists());self.assertTrue((dest/'preview.html').exists())
if __name__=='__main__':torch.set_num_threads(4);unittest.main()
