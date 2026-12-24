"""RGB controls using the unchanged archived LFE update/monitor/recovery functions."""
import argparse,time,json,subprocess,copy
from pathlib import Path
import numpy as np
import torch
from . import lfe_ablation_run as a
from . import lfe_ablation_score as score
from .lfe_rgb_model import RGBControl
f=a.f;O=f.ROOT/'pvst_msfcl_lfe_rgb_cnn_control_v1';HIST=a.O;NEW=('RGB_CNN','RGB_STEM')

def model(arm,seed,state):
 rng=f.rng()
 try:torch.manual_seed(seed);return RGBControl(arm,state,seed)
 finally:f.setrng(rng)
def build(arm,seed,cfg):
 ref=next(q for q in cfg['initial'] if q['arm']==arm and q['seed']==seed)
 assert f.sha(ref['file'])==ref['sha256']
 raw=next(q for q in f.read(a.FULL/'protocol.json')['initial'] if q['seed']==seed)
 m=model(arm,seed,torch.load(raw['file'],weights_only=True,map_location='cpu'));m.load_state_dict(torch.load(ref['file'],weights_only=True,map_location='cpu'));m.cuda()
 return m,torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
def terms(m,out,g):
 if m.arm=='RGB_STEM':return ORIGINAL_TERMS(m,out,g)
 p=f.old.loss_module().pixel_terms(out['logits'],g);return p,p.new_zeros(()),p.sum()
ORIGINAL_TERMS=a.terms

def prepare():
 O.mkdir(exist_ok=True);base=f.read(a.FULL/'protocol.json');hist=f.read(HIST/'protocol.json')
 for ident in [f.read(HIST/'source_identity.json'),f.read(a.FULL/'source_identity.json')]:
  for path,digest in ident['files'].items():assert f.sha(path)==digest,path
 frames=f.read(a.FULL/'training_frames.json');plans=[f.read(a.FULL/f'plan_epoch{e}.json') for e in range(1,6)]
 assert len(frames)==19394
 for e,p in enumerate(plans,1):
  assert p==json.loads(json.dumps(f.mixed_plan(frames,e)));flat=[j for b in p['batches'] for j in b];assert sorted(flat)==list(range(19394));assert len(p['batches'])==2425 and len(p['batches'][-1])==2
 for q in frames:
  for tag in ['rgb','mask']:
   st=Path(q[tag]).stat();assert [st.st_size,st.st_mtime_ns]==q[tag+'_stat']
 roles=[{q['source'] for q in base['sets'][k]} for k in ['train','calibration','old','expanded']]+[set(base['protected_sources'])];assert sum(map(len,roles))==len(set.union(*roles))
 references=[]
 for arm,root in [('FULL',a.FULL),('FREE_STEM',HIST/'FREE_STEM')]:
  for seed in [17,29]:
   ck=root/str(seed)/'encoder/epoch05.pt';references.append(dict(system=arm,seed=seed,last_file=str(ck),last_sha=f.sha(ck)))
 refs=[];counts=[];exceptions=[]
 for seed in [17,29]:
  ref=next(q for q in base['initial'] if q['seed']==seed);assert f.sha(ref['file'])==ref['sha256'];raw=torch.load(ref['file'],weights_only=True,map_location='cpu')
  for arm in NEW:
   m=model(arm,seed,raw);st=m.state_dict();special=[]
   for k,v in st.items():
    if k.startswith('residual.'):special.append(k)
    elif arm=='RGB_CNN' and k=='pixel.0.weight':assert torch.equal(v,raw[k][:,:128]);special.append(k)
    else:assert torch.equal(v,raw[k]),(arm,k)
   path=O/arm/str(seed)/'initial.pt'
   if path.exists():
    old=torch.load(path,weights_only=True,map_location='cpu');assert old.keys()==st.keys();assert all(torch.equal(v,old[k]) for k,v in st.items())
   else:f.atomic(path,st)
   refs.append(dict(arm=arm,seed=seed,file=str(path),sha256=f.sha(path),FULL_initial_sha=ref['sha256']));counts.append(dict(arm=arm,seed=seed,**m.counts()));exceptions.append(dict(arm=arm,seed=seed,shared_exact=True,exceptions=';'.join(special),removed='windows.*,pool.*,region.*' if arm=='RGB_CNN' else ''))
 # Symlink is only a read-only scorer reference; never passed to train/predict.
 link=O/'FREE_STEM'
 if not link.exists():link.symlink_to(HIST/'FREE_STEM',target_is_directory=True)
 assert link.resolve()==(HIST/'FREE_STEM').resolve()
 cfg={k:copy.deepcopy(hist[k]) for k in ['epochs','updates','supervised','batch','microbatch','lr','weight_decay','clip','precision','AMP','scheduler','augmentation','monitor_steps','monitors','sets','protected_sources','plan_sha','frame_inventory_sha']}
 cfg.update(reference_weights=references,initial=refs,stages={'RGB_CNN':['FREE_STEM','RGB_CNN'],'RGB_STEM':['FREE_STEM','RGB_CNN','RGB_STEM']},new_conditions=list(NEW),seeds=[17,29],primary='FULL-RGB_CNN IoU',practical_margin=.01,initial_rule='Kaiming uniform a=sqrt(5), actual fan_in; independent seed+8100; no bias in RGB input kernels',FULL_training_commit='f147f2afc8411cbf1616e905755398cd3f43c8d8',FREE_training_commit=f.read(HIST/'source_identity.json')['head'],code={str(p):f.sha(p) for p in [Path(__file__),Path(__file__).with_name('lfe_rgb_model.py'),Path(__file__).with_name('lfe_rgb_score.py')]})
 f.freeze(O/'protocol.json',cfg);f.write(O/'parameters.csv',counts);f.write(O/'initial_alignment.csv',exceptions);f.save(O/'source_identity.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=f.REPO,text=True).strip(),files=cfg['code'],FULL=f.read(a.FULL/'source_identity.json'),FREE=f.read(HIST/'source_identity.json')))
 return cfg,base,frames,plans

def install():
 a.O=O;a.build=build;a.terms=terms;score.O=O

def smoke(cfg,frames,plans):
 rt=f.runtime();install();out=[];timings=[];normal=[frames[j] for j in plans[0]['batches'][0]];tail=[frames[j] for j in plans[0]['batches'][-1]]
 for arm in NEW:
  for seed in [17,29]:
   m,opt=build(arm,seed,cfg);f.stream();m.eval()
   with torch.inference_mode():constant=float(m.residual(torch.nn.functional.pad(torch.ones(1,3,32,32,device='cuda'),[1]*4,mode='reflect')).abs().mean()) if arm=='RGB_CNN' else float(torch.cat([q(torch.ones(1,3,32,32,device='cuda')) for q in m.residual],1).abs().mean())
   assert constant>0
   warm=a.update(m,opt,normal);hot=a.update(m,opt,normal);end=a.update(m,opt,tail)
   assert all(hot['gradient_modules'][k]>0 for k in ['residual','backbone','dense','pixel'])
   assert (hot['gradient_modules']['pool']>0)==(arm=='RGB_STEM');assert (hot['gradient_modules']['region']>0)==(arm=='RGB_STEM')
   if arm=='RGB_CNN':assert not any(k.startswith(('windows.','pool.','region.')) for k in m.state_dict()) and hot['region']==0 and hot['aux_weight']==0
   m.eval();x=f.image(normal[0]['rgb'])
   with torch.inference_mode():z=m(x)['logits'].clone()
   a.dump(O/'smoke'/arm/str(seed),m,opt,3,[warm,hot,end]);n,op=build(arm,seed,cfg);q=torch.load(O/'smoke'/arm/str(seed)/'resume.pt',weights_only=False,map_location='cpu');n.load_state_dict(q['model']);op.load_state_dict(q['opt']);n.eval()
   with torch.inference_mode():err=float((n(x)['logits']-z).abs().max());assert err==0
   # Exact restored optimizer/RNG next-step comparison on real tail batch.
   f.setrng(q['rng']);one=a.update(m,opt,tail);f.setrng(q['rng']);two=a.update(n,op,tail);assert one['loss']==two['loss'];assert all(torch.equal(v,n.state_dict()[k]) for k,v in m.state_dict().items())
   out.append(dict(arm=arm,seed=seed,constant_response=constant,normal=hot,tail=end,restore_error=err,next_update_equal=True,counts=m.counts()));f.log('RGB SMOKE PASSED',arm,seed);del m,opt,n,op;torch.cuda.empty_cache()
 # Scoring fixture contains only two training samples, never development model forwards.
 from .lfe_rgb_score import summarize
 fixture_qs=normal[:2];real=[dict(q) for q in normal[:1]];a.fixture_plan(fixture_qs,real)
 for arm in ['FULL','FREE_STEM']+list(NEW):
  for seed in [17,29]:
   if arm in NEW:
    m,opt=build(arm,seed,cfg);q=torch.load(O/'smoke'/arm/str(seed)/'resume.pt',weights_only=False,map_location='cpu');m.load_state_dict(q['model']);del opt
   else:
    raw=next(q for q in f.read(a.FULL/'protocol.json')['initial'] if q['seed']==seed);state=torch.load(raw['file'],weights_only=True,map_location='cpu');m=a.construct(arm,seed,state).cuda()
    ref=next(q for q in cfg['reference_weights'] if q['system']==arm and q['seed']==seed);m.load_state_dict(torch.load(ref['last_file'],weights_only=True,map_location='cpu')['model'])
   a.fixture_predictions(m,arm,seed,fixture_qs,real)
   # Same RGB/batch1/FP32/full encode+decode; warm-up excluded; no cache-read timing.
   m.eval();x=f.image(normal[0]['rgb'])
   with torch.inference_mode():
    m(x);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    for _ in range(5):m(x)
    torch.cuda.synchronize();latency=(time.monotonic()-t)/5
   timings.append(dict(system=arm,seed=seed,batch=1,precision='FP32',seconds_per_frame=latency,allocated_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,weights='formal epoch5' if arm in ['FULL','FREE_STEM'] else 'discarded short preflight',sample=f.key(normal[0])))
   del m;torch.cuda.empty_cache()
 mini=dict(cfg,fixture=True,sets=f.read(O/'smoke/pipeline/fixture.json')['sets'],fixture_real=real)
 summarize(mini,fixture=True);f.write(O/'smoke/inference_cost.csv',timings)
 f.save(O/'smoke.json',dict(status='PASSED',runtime=rt,protocol_sha=f.sha(O/'protocol.json'),records=out,discarded_updates=20,formal_started=False))

def main():
 p=argparse.ArgumentParser();p.add_argument('--condition',choices=NEW+('all',),default='all');p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--summary-only',action='store_true');arg=p.parse_args();cfg,base,frames,plans=prepare();install()
 if arg.prepare_only:return
 if arg.smoke:smoke(cfg,frames,plans);return
 from .lfe_rgb_score import summarize
 if arg.summary_only:summarize(cfg);return
 assert f.read(O/'smoke.json')['status']=='PASSED' and f.read(O/'smoke.json')['protocol_sha']==f.sha(O/'protocol.json')
 f.runtime();phase='training';start=time.monotonic();code=1
 try:
  for arm in NEW if arg.condition=='all' else [arg.condition]:
   for seed in [17,29]:a.train(arm,seed,cfg,frames,plans,arg.resume)
   phase='prediction'
   for seed in [17,29]:a.predict(arm,seed,cfg)
   phase='summary';summarize(cfg);phase='training'
  code=0
 except Exception as exc:f.save(O/f'{phase}_failure.json',dict(error=repr(exc),exit_code=1));raise
 finally:
  with (O/'invocations.jsonl').open('a') as h:h.write(json.dumps(dict(phase=phase,seconds=time.monotonic()-start,exit_code=code))+'\n')
if __name__=='__main__':main()
