"""Research-critical parity contracts; no training or GPU."""
import unittest
import numpy as np
import torch
from research_tools.xyz_pilot import visual_fullframe_run as r
from research_tools.xyz_pilot import visual_fullframe_score as score
class FullFrameContracts(unittest.TestCase):
 def test_exact_archived_batches_and_tail(self):
  frames=r.f.read(r.L/'training_frames.json')
  for ep in range(1,6):
   p=r.f.read(r.L/f'plan_epoch{ep}.json');flat=sum(p['batches'],[]);self.assertEqual(len(flat),19394);self.assertEqual(len(set(flat)),19394);self.assertEqual(len(p['batches']),2425);self.assertEqual(len(p['batches'][-1]),2);self.assertEqual(p['batches'],r.f.mixed_plan(frames,ep)['batches'])
 def test_initial_shapes_and_actual_seed_variation(self):
  a=r.model_init(17);b=r.model_init(29);old=torch.load(r.xy.OUT/'initial.pt',weights_only=True,map_location='cpu');self.assertEqual(set(a.state_dict()),set(old));self.assertEqual(sum(p.numel() for p in a.parameters()),1733898)
  for key,v in a.state_dict().items():
   self.assertEqual(v.shape,old[key].shape)
   if key.startswith(('local.','pool_score.')) and not key.startswith('local.uvz.'):self.assertTrue(torch.equal(v,b.state_dict()[key]))
  self.assertFalse(torch.equal(a.pixel[0].weight,b.pixel[0].weight));self.assertFalse(a.empty.requires_grad);self.assertFalse(any(p.requires_grad for p in a.empty_pos.parameters()))
 def test_input_has_no_supervision_or_geometry(self):
  r._INDEX=r.f.read(r.O/'cache_index.json');q=r.f.read(r.L/'training_frames.json')[0];x=r.frame(q);self.assertNotIn('gt_work',x);self.assertNotIn('mask',x);self.assertNotIn('xyz_provider',x);self.assertEqual(x['points'].numel(),240*432);self.assertTrue(torch.all(x['point_coordinates'][:,2]==0));self.assertEqual(tuple(x['patch_grid'].shape),(1024,18,31));self.assertEqual(int(x['counts'].sum()),240*432)
 def test_existing_LFE_scoring_and_real_counts(self):
  cfg=r.f.read(r.L/'protocol.json');row=cfg['sets']['old'][0];cuts={(int(q['seed']),q['system']):float(q['threshold']) for q in r.f.csvrows(r.L/'thresholds.csv')};orig=r.f.csvrows(r.L/'clip_metrics.csv')
  for seed in [17,29]:
   with np.load(score.path(seed,'LFE_FULL','old',row['clip'])) as a:met,_=r.f.old.ex.score(a['z'],a['gt'],cuts[seed,'FORENSIC'])
   ref=next(q for q in orig if int(q['seed'])==seed and q['system']=='FORENSIC' and q['scope']=='old' and q['clip']==row['clip'])
   for key in score.COLS:self.assertAlmostEqual(met[key],float(ref[key]),places=12)
   audit=r.f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1';plan=r.f.read(audit/'real_plan.json');q=plan[0];z=np.load(audit/'replay/full'/str(seed)/'real'/q['clip']/f"{q['frame']:04}.npy");ref=next(x for x in r.f.csvrows(audit/'full_real_frames.csv') if int(x['seed'])==seed and x['clip']==q['clip'] and int(x['frame'])==q['frame']);self.assertAlmostEqual(float((z>=cuts[seed,'FORENSIC']).mean()),float(ref['FPR']),places=12)
if __name__=='__main__':unittest.main()
