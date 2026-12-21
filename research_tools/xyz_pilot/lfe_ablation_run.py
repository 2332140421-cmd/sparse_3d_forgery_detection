"""LFE full-frame component ablation; region default, backbone independently launched."""
import argparse,copy,time,json,math,subprocess
from pathlib import Path
import numpy as np
import torch
from . import lfe_fullframe_run as f
from .learnable_forensic_encoder import ForensicEncoder,region_loss
from .lfe_ablation_model import AblationEncoder,REGION,BACKBONE,ARMS
O=f.ROOT/'pvst_msfcl_lfe_component_ablation_v1';FULL=f.OUT;SEEDS=(17,29)
def log(*x):print(*x,flush=True)
def save(p,x):f.save(p,x)
def prepare():
 O.mkdir(exist_ok=True);cfg=f.read(FULL/'protocol.json');identity=f.read(FULL/'source_identity.json')
 assert identity['head']=='f147f2afc8411cbf1616e905755398cd3f43c8d8';assert all(f.sha(p)==h for p,h in identity['files'].items())
 frames=f.read(FULL/'training_frames.json');plans=[f.read(FULL/f'plan_epoch{e}.json') for e in range(1,6)]
 assert len(frames)==19394 and cfg['updates']==12125 and cfg['supervised']==96970 and f.read(FULL/'smoke.json')['microbatch']==8
 assert all(p==json.loads(json.dumps(f.mixed_plan(frames,e+1))) for e,p in enumerate(plans))
 for q in frames:
  for tag in ['rgb','mask']:
   st=Path(q[tag]).stat();assert [st.st_size,st.st_mtime_ns]==q[tag+'_stat'],q[tag]
 roles=[{q['source'] for q in cfg['sets'][k]} for k in ['train','calibration','old','expanded']]+[set(cfg['protected_sources'])];assert sum(map(len,roles))==len(set.union(*roles))
 if (O/'FULL_reuse.json').exists():
  ref=f.read(O/'FULL_reuse.json')
  for q in ref['weights']:assert f.sha(FULL/str(q['seed'])/'encoder/epoch05.pt')==q['last_sha']
  for q in ref['prediction_files']:
   st=Path(q['path']).stat();assert [st.st_size,st.st_mtime_ns]==[q['bytes'],q['mtime_ns']],q['path']
 initial=[];counts=[];common=[]
 for seed in SEEDS:
  ref=next(q for q in cfg['initial'] if q['seed']==seed);assert f.sha(ref['file'])==ref['sha256'];state=torch.load(ref['file'],map_location='cpu',weights_only=True)
  for arm in ARMS:
   if arm=='FULL':continue
   m=construct(arm,seed,state);path=O/arm/str(seed)/'initial.pt'
   if not path.exists():f.atomic(path,m.state_dict())
   else:
    prev=torch.load(path,map_location='cpu',weights_only=True)
    for k,v in m.state_dict().items():
     if arm=='FREE_STEM' and k.startswith('residual.') and k.endswith('.weight'):torch.testing.assert_close(v,prev[k],rtol=0,atol=1e-7)
     else:assert torch.equal(v,prev[k]),(arm,k)
    m.load_state_dict(prev)
   expected=[]
   for key,v in m.state_dict().items():
    special=(arm=='FREE_STEM' and key.startswith('residual.') and key.endswith('.weight')) or (arm=='SINGLE_SCALE' and key.startswith(('residual.0.','residual.2.')))
    if not special:assert torch.equal(v,state[key]),(arm,key)
    else:expected.append(key)
   initial.append(dict(arm=arm,seed=seed,file=str(path),sha256=f.sha(path),FULL_initial_sha=ref['sha256'],expected_nonidentical=expected));counts.append(dict(arm=arm,seed=seed,**m.counts()));common.append(dict(arm=arm,seed=seed,all_shared_initial_tensors_equal=True,expected_exceptions=';'.join(expected)))
 if (O/'free_initial_materialization.json').exists():
  assert all(f.sha(q['file'])==q['sha256'] for q in f.read(O/'free_initial_materialization.json')['initial'])
 code={str(p):f.sha(p) for p in [Path(__file__),Path(__file__).with_name('lfe_ablation_model.py'),Path(__file__).with_name('lfe_ablation_score.py')]}
 protocol=dict(FULL_reuse_sha=f.sha(O/'FULL_reuse.json') if (O/'FULL_reuse.json').exists() else None,FULL_training_commit=identity['head'],FULL_protocol_sha=f.sha(FULL/'protocol.json'),FULL_model_sha=cfg['code'][str(Path(f.old.__file__).with_name('learnable_forensic_encoder.py'))],seeds=list(SEEDS),stages=dict(region=list(REGION),backbone=list(BACKBONE)),initial=initial,counts=counts,epochs=5,updates=12125,supervised=96970,batch=8,microbatch=8,lr=cfg['lr'],weight_decay=cfg['weight_decay'],clip=cfg['clip'],precision=cfg['precision'],AMP=False,scheduler=None,augmentation=cfg['augmentation'],monitor_steps=cfg['monitor_steps'],monitors=cfg['monitors'],sets=cfg['sets'],protected_sources=cfg['protected_sources'],plan_sha=cfg['plan_sha'],frame_inventory_sha=f.sha(FULL/'training_frames.json'),loss='original balanced BCE + soft Dice; aux lambda .25 except NO_AUX/DENSE_ONLY=0; pixel scale unchanged',primary_contrast='FULL-DENSE_ONLY',exploratory='FULL-NO_READ;NO_AUX-DENSE_ONLY;FULL-NO_AUX;NO_READ-DENSE_ONLY;interaction;FULL-backbone',FREE_STEM_materialization=f.read(O/'free_initial_materialization.json') if (O/'free_initial_materialization.json').exists() else None,kernel_initial_rule='SINGLE_SCALE middle5 copy exact; new branches Gaussian .01 under isolated seed+100+branch; shared weights never redrawn',code=code)
 f.freeze(O/'protocol.json',protocol);f.write(O/'parameters.csv',counts);f.write(O/'initial_parity.csv',common);save(O/'source_identity.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=f.REPO,text=True).strip(),files=code,FULL_original=identity));return protocol,cfg,frames,plans

def materialize_free_initials():
 f.runtime();O.mkdir(exist_ok=True)
 marker=O/'free_initial_materialization.json'
 if marker.exists():
  assert all(f.sha(q['file'])==q['sha256'] for q in f.read(marker)['initial']);return
 base=f.read(FULL/'protocol.json');rec=[]
 for seed in SEEDS:
  original=next(q for q in base['initial'] if q['seed']==seed);state=torch.load(original['file'],weights_only=True,map_location='cpu');native=ForensicEncoder().cuda();native.load_state_dict(state);projected={k:v.clone() for k,v in state.items()}
  for i,m in enumerate(native.residual):projected[f'residual.{i}.weight']=m.kernel().detach().cpu().clone()
  path=O/'FREE_STEM'/str(seed)/'initial.pt'
  if path.exists():
   archive=O/'preflight_history'/f'FREE_STEM_{seed}_CPU_projected.pt'
   if not archive.exists():path.rename(archive)
  f.atomic(path,projected);rec.append(dict(seed=seed,file=str(path),sha256=f.sha(path),FULL_initial_sha=original['sha256']));del native;torch.cuda.empty_cache()
 save(marker,dict(method='copy actual CUDA FP32 effective constrained kernels; preserve all other archived initial tensors',initial=rec))

def construct(arm,seed,state):
 rng=f.rng();torch.manual_seed(seed);m=AblationEncoder(arm);m.load_state_dict(state);m.configure(seed);f.setrng(rng);return m

def build(arm,seed,cfg):
 ref=next(q for q in cfg['initial'] if q['seed']==seed and q['arm']==arm);assert f.sha(ref['file'])==ref['sha256'];rng=f.rng();torch.manual_seed(seed);m=AblationEncoder(arm)
 # Configure before transformed initial loads; for FREE/SINGLE this first configuration is discarded.
 raw=torch.load(next(q for q in f.read(FULL/'protocol.json')['initial'] if q['seed']==seed)['file'],weights_only=True,map_location='cpu');m.load_state_dict(raw);m.configure(seed);m.load_state_dict(torch.load(ref['file'],weights_only=True,map_location='cpu'));m.cuda();f.setrng(rng)
 return m,torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
def terms(m,out,g):
 pixel=f.old.loss_module().pixel_terms(out['logits'],g)
 if m.use_aux:reg=region_loss(out['region_logits'],g);total=pixel.sum()+.25*reg
 else:
  with torch.no_grad():reg=region_loss(out['region_logits'].detach(),g)
  total=pixel.sum()
 return pixel,reg,total

def update(m,opt,qs,micro=8):
 m.train();opt.zero_grad(set_to_none=True);m.before_step();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic();vals=[];readtime=0
 for lo in range(0,len(qs),micro):
  part=qs[lo:lo+micro];st=time.monotonic();x=torch.cat([f.image(q['rgb']) for q in part]);g=torch.cat([f.image(q['mask'],True) for q in part]);torch.cuda.synchronize();readtime+=time.monotonic()-st;out=m(x);shapes={k:list(out[k].shape) for k in ['H','F_rel','logits']};shapes.update(input=list(x.shape),pixel_input=[len(x),m.pixel[0].in_channels,*out['H'].shape[-2:]]);p,reg,total=terms(m,out,g);assert torch.isfinite(total);(total*(len(part)/len(qs))).backward();vals.append((len(part),float(p[0].detach()),float(p[1].detach()),float(reg.detach())));del out,x,g
 groups={}
 for name,prefix in [('residual','residual.'),('backbone','stage'),('dense','dense.'),('pool','pool.'),('pixel','pixel.'),('region','region.'),('windows_total_including_FFN','windows.')]:
  gg=[p.grad.float().square().sum() for n,p in m.named_parameters() if n.startswith(prefix) and p.grad is not None];groups[name]=float(torch.stack(gg).sum().sqrt()) if gg else 0.
 if not m.read_region:assert float(m.pixel[0].weight.grad[:,128:].abs().max())==0
 assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
 grad=float(torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.));assert math.isfinite(grad);opt.step();m.after_step();torch.cuda.synchronize();v=np.sum([np.array(r[1:])*r[0] for r in vals],axis=0)/len(qs)
 return dict(shapes=shapes,frames=len(qs),keys=';'.join(f"{q['clip']}:{q['frame']}" for q in qs),BCE=float(v[0]),Dice_loss=float(v[1]),region=float(v[2]),aux_weight=.25 if m.use_aux else 0.,loss=float(v[0]+v[1]+(.25*v[2] if m.use_aux else 0.)),gradient=grad,gradient_modules=groups,lr=opt.param_groups[0]['lr'],AMP_skipped=0,NaN=0,Inf=0,seconds=time.monotonic()-t,read_seconds=readtime,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
def dump(folder,m,opt,step,history):f.atomic(folder/'resume.pt',dict(model=m.state_dict(),opt=opt.state_dict(),step=step,history=history,rng=f.rng(),protocol_sha=f.sha(O/'protocol.json'),scheduler=None,scaler=None))
def observe(m,cfg,folder,step,seen,full=False,small=False):
 dest=folder/'observations'/f'{step:05}'
 if (dest/'done.json').exists():return
 groups={k:cfg['monitors'][k] for k in ['train64','cal_small','old4']}
 if full:groups['cal_full']=[q for r in cfg['sets']['calibration'] for q in f.target_rows(r)]
 rr=[]
 with f.evaluation(m):
  for name,qs in groups.items():
   for q in qs[:1] if small else qs:
    out=m(f.image(q['rgb']));g=f.image(q['mask'],True);p,reg,total=terms(m,out,g);met,_=f.old.ex.score(out['logits'][0].cpu().numpy()[None],g[0].cpu().numpy()[None],0);rr.append(dict(group=name,step=step,source=q['source'],clip=q['clip'],frame=q['frame'],seen=int(f.key(q) in seen),loss=float(total),**met))
 f.write(dest/'frames.csv',rr)
 from .lfe_fullframe_score import average
 cols=['AP','IoU','FPR','recall','loss'];a=average(rr,['group','source','clip'],cols);a=average(a,['group','source'],cols);a=average(a,['group'],cols);f.write(dest/'macro.csv',a);save(dest/'done.json',dict(step=step));log('MONITOR',folder,step,a)

def train(arm,seed,cfg,frames,plans,resume):
 folder=O/arm/str(seed)/'encoder';folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():log('SKIP COMPLETE',arm,seed);return
 m,opt=build(arm,seed,cfg);f.stream();step=0;history=[];queue=[(p['epoch'],b) for p in plans for b in p['batches']]
 if (folder/'resume.pt').exists():
  assert resume,'Existing state requires --resume';q=torch.load(folder/'resume.pt',weights_only=False,map_location='cpu');assert q['protocol_sha']==f.sha(O/'protocol.json');m.load_state_dict(q['model']);opt.load_state_dict(q['opt']);step=q['step'];history=q['history'];f.setrng(q['rng'])
 if (folder/'curve.csv').exists():
  pending=max(0,len(f.csvrows(folder/'curve.csv'))-step)
  if pending:
   with (folder/'resume_events.jsonl').open('a') as h:h.write(json.dumps(dict(step=step,replayed_updates=pending))+'\n')
  if history:f.write(folder/'curve.csv',history)
  else:(folder/'curve.csv').unlink()
 if step>0 and step%2425==0 and not (folder/f'epoch{step//2425:02}.pt').exists():f.atomic(folder/f'epoch{step//2425:02}.pt',dict(model=m.state_dict(),step=step))
 seen={f.key(frames[j]) for _,b in queue[:step] for j in b}
 if step in cfg['monitor_steps']:observe(m,cfg,folder,step,seen,step>0 and step%2425==0)
 for n,(ep,b) in enumerate(queue,1):
  if n<=step:continue
  rec=update(m,opt,[frames[j] for j in b]);rec.update(arm=arm,seed=seed,step=n,epoch=ep,successful_updates=n);history.append(rec);seen.update(f.key(frames[j]) for j in b)
  if n%25==0 or n in cfg['monitor_steps'] or n==12125:dump(folder,m,opt,n,history)
  f.append_row(folder/'curve.csv',rec);log(arm,seed,'epoch',ep,'step',n,'/12125','loss',rec['loss'],'LR',rec['lr'],'seconds',rec['seconds'],'ETA_updates',round(np.mean([q['seconds'] for q in history[-50:]])*(12125-n)))
  if n%2425==0:f.atomic(folder/f'epoch{ep:02}.pt',dict(model=m.state_dict(),step=n))
  if n in cfg['monitor_steps']:observe(m,cfg,folder,n,seen,n%2425==0)
 save(folder/'complete.json',dict(status='COMPLETE',updates=12125,supervised=96970));del m,opt;torch.cuda.empty_cache()
def predict(arm,seed,cfg):
 m,opt=build(arm,seed,cfg);del opt;ck=O/arm/str(seed)/'encoder/epoch05.pt';state=torch.load(ck,map_location='cpu',weights_only=True);assert state['step']==12125;m.load_state_dict(state['model']);m.eval().requires_grad_(False);digest=f.sha(ck)
 real=f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/real_plan.json')
 with torch.inference_mode():
  for split in ['calibration','old','expanded','real']:
   rs=cfg['sets'][split] if split!='real' else [dict(clip=n,qs=[q for q in real if q['clip']==n]) for n in sorted({q['clip'] for q in real})]
   for r in rs:
    path=O/arm/str(seed)/'predictions'/split/f"{r['clip']}.npz"
    if path.exists():
     with np.load(path) as q:assert str(q['checkpoint_sha'])==digest
     continue
    qs=r['qs'] if split=='real' else f.target_rows(r);zs=[]
    for q in qs:zs.append(m(f.image(q['rgb']))['logits'][0].cpu().numpy())
    z=np.stack(zs);assert np.isfinite(z).all();g=np.zeros_like(z,dtype=bool) if split=='real' else np.stack([f.image(q['mask'],True,'cpu')[0].numpy() for q in qs]);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as h:np.savez(h,z=z,gt=g,frame=np.array([q['frame'] for q in qs]),checkpoint_sha=digest)
    path.with_suffix('.tmp').replace(path);log('PREDICT',arm,seed,split,r['clip'],len(qs))
 del m;torch.cuda.empty_cache()

@torch.inference_mode()
def fixture_predictions(m,arm,seed,qs,real):
 root=O/'smoke/pipeline';m.eval()
 for split in ['calibration','old','expanded','real']:
  for q in real if split=='real' else qs:
   path=root/arm/str(seed)/'predictions'/split/f"{q['clip']}.npz";path.parent.mkdir(parents=True,exist_ok=True);z=m(f.image(q['rgb']))['logits'][0].cpu().numpy();g=np.zeros_like(z,dtype=bool) if split=='real' else f.image(q['mask'],True,'cpu')[0].numpy();np.savez(path,z=z[None],gt=g[None],frame=np.array([q['frame']]))

def fixture_plan(qs,real):
 rows=[dict(clip=q['clip'],source=q['source'],frames=[[q['frame'],q['rgb']]],targets={str(q['frame']):q['mask']}) for q in qs]
 save(O/'smoke/pipeline/fixture.json',dict(sets={k:rows for k in ['calibration','old','expanded']},real=real,warning='Training examples reused solely to exercise score/report interfaces; not formal calibration/development, no scientific scores'))

def smoke(cfg,base,frames,plans):
 rt=f.runtime();folder=O/'smoke';folder.mkdir(exist_ok=True);normal=[frames[j] for j in plans[0]['batches'][0]];tail=[frames[j] for j in plans[0]['batches'][-1]];records=[];full=[];fixture_qs=normal[:2];real=f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/real_plan.json')[:1];fixture_plan(fixture_qs,real)
 # FULL unchanged: same archived initial, original stream, initial output and exact one-step parity.
 for seed in SEEDS:
  ref=next(q for q in base['initial'] if q['seed']==seed);state=torch.load(ref['file'],weights_only=True,map_location='cpu');m=construct('FULL',seed,state).cuda();m.before_step();opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);native,no=f.build(base,seed)
  with f.evaluation(m),f.evaluation(native):
   x=f.image(normal[0]['rgb']);error=float((m(x)['logits']-native(x)['logits']).abs().max());assert error==0
  f.stream();a=update(m,opt,normal);f.stream();b=f.batch_update(native,no,normal,8);err=max(float((v-native.state_dict()[k]).abs().max()) for k,v in m.state_dict().items());assert err==0 and a['loss']==b['loss']
  ck=FULL/str(seed)/'encoder/epoch05.pt';m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model']);m.eval()
  row=base['sets']['old'][0];qs=f.target_rows(row);samples=[qs[0],qs[len(qs)//2]]
  with np.load(FULL/str(seed)/'predictions/FORENSIC/old'/f"{row['clip']}.npz") as archive,torch.inference_mode():
   replay=max(float(np.abs(m(f.image(q['rgb']))['logits'][0].cpu().numpy()-archive['z'][list(archive['frame']).index(q['frame'])]).max()) for q in samples);assert replay==0
  fixture_predictions(m,'FULL',seed,fixture_qs,real)
  full.append(dict(seed=seed,initial_output_error=error,one_step_parameter_error=err,one_step_loss_difference=a['loss']-b['loss'],last_replay_max_abs=replay,frames=2,initial_sha=ref['sha256'],last_sha=f.sha(ck)));del m,opt,native,no;torch.cuda.empty_cache()
 for arm in REGION+BACKBONE:
  for seed in SEEDS:
   m,opt=build(arm,seed,cfg);f.stream();free_initial_error=None
   if arm=='FREE_STEM':
    ref,no=f.build(base,seed)
    with f.evaluation(m),f.evaluation(ref):
     x=f.image(normal[0]['rgb']);aa=m(x)['logits'];bb=ref(x)['logits'];free_initial_error=float((aa-bb).abs().max());torch.testing.assert_close(aa,bb,rtol=1e-4,atol=1e-4)
    del ref,no;torch.cuda.empty_cache()
   before={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};rec=update(m,opt,normal);assert all(rec['gradient_modules'][k]>0 for k in ['residual','backbone','dense','pixel']);assert (rec['gradient_modules']['region']>0)==m.use_aux;assert (rec['gradient_modules']['pool']>0)==(m.read_region or m.use_aux)
   tailrec=update(m,opt,tail)
   if not m.read_region:assert torch.equal(m.pixel[0].weight[:,128:].cpu(),before['pixel.0.weight'][:,128:])
   if not m.read_region and not m.use_aux:assert all(torch.equal(v.cpu(),before[k]) for k,v in m.state_dict().items() if k.startswith(('pool.','region.')))
   if arm=='FREE_STEM':
    dev=max(float((q.kernel()[:,:,q.k//2,q.k//2]+1).abs().max()) for q in m.residual);assert dev>0
   else:dev=0.
   m.eval()
   with torch.inference_mode():z=m(f.image(normal[0]['rgb']))['logits'].clone()
   f.atomic(folder/arm/f'{seed}.pt',dict(model=m.state_dict(),opt=opt.state_dict(),rng=f.rng()));n,op=build(arm,seed,cfg);q=torch.load(folder/arm/f'{seed}.pt',weights_only=False,map_location='cpu');n.load_state_dict(q['model']);op.load_state_dict(q['opt']);n.eval()
   with torch.inference_mode():error=float((z-n(f.image(normal[0]['rgb']))['logits']).abs().max());assert error==0
   aux_shared=0.
   if m.use_aux:
    m.zero_grad(set_to_none=True);out=m(f.image(normal[0]['rgb']));lr=region_loss(out['region_logits'],f.image(normal[0]['mask'],True));lr.backward();aux_shared=float(m.dense[0].weight.grad.norm());assert aux_shared>0
   observe(n,cfg,folder/arm/str(seed),0,set(),small=True);fixture_predictions(n,arm,seed,fixture_qs,real);records.append(dict(arm=arm,seed=seed,normal=rec,tail=tailrec,restore_error=error,aux_only_dense_gradient=aux_shared,free_center_deviation=dev,free_initial_logit_error=free_initial_error,shapes=rec['shapes'],counts=m.counts()));del m,opt,n,op;torch.cuda.empty_cache();save(folder/arm/str(seed)/'record.json',records[-1]);log('SMOKE',arm,seed,'PASSED')
 # Complete CPU metric parity from prior independent full-frame audit, plus fresh packet validation.
 from .lfe_ablation_score import verify_full,smoke_summary
 verification=verify_full(base);summary=smoke_summary(cfg)
 save(O/'smoke.json',dict(status='PASSED',protocol_sha=f.sha(O/'protocol.json'),runtime=rt,FULL=full,records=records,FULL_metrics=verification,summary=summary,formal_started=False,discarded_updates=28));log('ALL PREFLIGHT PASSED; formal not started')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['region','backbone'],default='region');p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--summary-only',action='store_true');a=p.parse_args()
 if a.smoke:materialize_free_initials()
 cfg,base,frames,plans=prepare()
 if a.prepare_only:return
 if a.smoke:smoke(cfg,base,frames,plans);return
 from .lfe_ablation_score import summarize
 if a.summary_only:
  try:summarize(cfg,a.stage)
  except Exception as exc:save(O/a.stage/'summary_failure.json',dict(error=repr(exc),exit_code=1));raise
  return
 assert f.read(O/'smoke.json')['status']=='PASSED' and f.read(O/'smoke.json')['protocol_sha']==f.sha(O/'protocol.json');
 if (O/a.stage/'complete.json').exists():log('COMPLETE; use --summary-only to rebuild report');return
 rt=f.runtime();save(O/a.stage/'runtime.json',rt);start=time.monotonic();phase='training';code=1
 try:
  for arm in cfg['stages'][a.stage]:
   for seed in SEEDS:train(arm,seed,cfg,frames,plans,a.resume)
  phase='prediction'
  for arm in cfg['stages'][a.stage]:
   for seed in SEEDS:predict(arm,seed,cfg)
  phase='summary';summarize(cfg,a.stage);code=0;save(O/a.stage/'complete.json',dict(status='COMPLETE',seconds=time.monotonic()-start,exit_code=0))
 except Exception as exc:save(O/a.stage/f'{phase}_failure.json',dict(error=repr(exc),exit_code=1));raise
 finally:
  with (O/a.stage/'invocations.jsonl').open('a') as h:h.write(json.dumps(dict(phase=phase,seconds=time.monotonic()-start,exit_code=code,resume=a.resume))+'\n')
if __name__=='__main__':main()
