"""BASE_A_FULL: original XYDepth, exact archived LFE full-frame batch plans."""
import argparse,time,json,subprocess,sys,contextlib
from pathlib import Path
import numpy as np
import torch
from . import lfe_fullframe_run as f
from . import xy_depth_run as xy
from .xy_depth_model import XYDepth,ROUTE,UV,HW,PAD,GRID
from . import ainpaint_spatial as spatial
O=f.ROOT/'pvst_msfcl_diffueraser_visual_fullframe_v1';L=f.OUT
R0=xy.core.DATA/'training/epoch03.pt'
SEEDS=(17,29)
def save(name,x):f.save(O/name,x)
def write(name,x):f.write(O/name,x)
def log(*x):print(*x,flush=True)
def frame(q):
 path=Path(f.read(O/'cache_index.json')[q['rgb']]) if _INDEX is None else Path(_INDEX[q['rgb']])
 packet=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
 assert packet.get('frame_index',packet.get('frame'))==q['frame'] and tuple(packet.get('dino_padded_hw',PAD))==PAD
 patch=packet.get('patch',packet.get('a'));assert 'rgb' not in packet or packet['rgb']==q['rgb'];assert tuple(patch.shape)==(1024,*GRID) and torch.isfinite(patch).all()
 rgb=torch.from_numpy(xy.core.image(q['rgb'],'RGB').reshape(-1,3))
 return dict(ROUTE,frame_index=q['frame'],patch_grid=patch,point_rgb=rgb,point_coordinates=torch.cat((UV,torch.zeros(len(UV),1)),1),supervised=True)
_INDEX=None
def model_init(seed):
 torch.manual_seed(seed);m=XYDepth();ref=torch.load(xy.B/'initial.pt',map_location='cpu',weights_only=True);state=m.state_dict()
 for k,v in ref.items():
  if k in state and (k.startswith('local.') or k.startswith('pool_score.')):assert state[k].shape==v.shape;state[k]=v
 m.load_state_dict(state);return m

def prepare():
 O.mkdir(exist_ok=True);c=f.read(L/'protocol.json');frames=f.read(L/'training_frames.json');plans=[f.read(L/f'plan_epoch{e}.json') for e in range(1,6)]
 assert len(frames)==19394 and c['updates']==12125 and c['supervised']==96970
 for q in frames:
  for tag in ['rgb','mask']:
   st=Path(q[tag]).stat();assert [st.st_size,st.st_mtime_ns]==q[tag+'_stat'],f'changed LFE training input: {q[tag]}'
 assert all(p==json.loads(json.dumps(f.mixed_plan(frames,i+1))) for i,p in enumerate(plans))
 roles={k:{q['source'] for q in c['sets'][k]} for k in ['train','calibration','old','expanded']};roles['protected']=set(c['protected_sources'])
 assert sum(map(len,roles.values()))==len(set.union(*roles.values()))
 first=f.read(xy.core.DATA/'first_run.json');pre={q['source'] for q in first['train']};assert not pre & set.union(*(roles[k] for k in ['calibration','old','expanded','protected']))
 assert {q['method'] for q in first['train']}=={'OPN','STTN'}
 identity=f.read(xy.CORE/'identity.json');assert f.sha(R0)==identity['checkpoint_sha256']
 oldcfg=f.read(xy.OUT/'config.json');assert oldcfg['observations']['checkpoint_sha256']==identity['checkpoint_sha256']
 # Exact historical construction, independent of the already supervised A endpoint.
 original=xy.model_init();archive=torch.load(xy.OUT/'initial.pt',weights_only=True,map_location='cpu');assert all(torch.equal(v,archive[k]) for k,v in original.state_dict().items())
 # Existing source caches are immutable; use only explicit same-method/clip/frame paths.
 wp=f.read(xy.PRIOR/'protocol.json');expanded=f.old.read(f.old.ex.OUT/'manifest.json');allq=frames+[q for split in ['calibration','old','expanded'] for r in c['sets'][split] for q in f.target_rows(r)]+f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/real_plan.json')
 index={};inventory=[]
 for q in allq:
  real='/input_frames/' in q['rgb'];vid=('real/' if real else 'DiffuEraser/')+q['clip'];key=f"{vid}/{q['frame']}"
  candidates=[]
  if key in wp['cache_routes']:candidates.append(Path(wp['cache_routes'][key]))
  for base,sub in [(xy.PRIOR,'cache'),(xy.OLD,'cache'),(xy.CORE,'cache'),(f.old.ex.OUT,'features')]:candidates.append(base/sub/vid/f"{q['frame']:05}.pt")
  found=next((p for p in candidates if p.is_file()),None);dest=O/'patch'/('real' if real else 'DiffuEraser')/q['clip']/f"{q['frame']:05}.pt";index[q['rgb']]=str(found or dest)
  inventory.append(dict(rgb=q['rgb'],clip=q['clip'],frame=q['frame'],reused=bool(found),cache=str(found or dest)))
 f.freeze(O/'cache_index.json',index);write('cache_inventory.csv',inventory)
 init=[]
 for s in SEEDS:
  path=O/str(s)/'initial.pt';m=model_init(s)
  if path.exists():assert all(torch.equal(v,torch.load(path,weights_only=True,map_location='cpu')[k]) for k,v in m.state_dict().items())
  else:f.atomic(path,{k:v.detach().cpu() for k,v in m.state_dict().items()})
  init.append(dict(seed=s,path=str(path),sha=f.sha(path),parameters=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)))
 assert init[0]['sha']!=init[1]['sha']
 cfg=dict(seeds=list(SEEDS),epochs=5,updates=12125,updates_per_epoch=2425,supervised=96970,frames=19394,batch=8,microbatch=1,precision='BF16 autocast, FP32 loss/master, no GradScaler; original A',lr=oldcfg['lr'],weight_decay=oldcfg['weight_decay'],clip=oldcfg['clip'],scheduler=None,augmentation='none; exact LFE same RGB and full pixel targets',loss='original balanced BCE + per-frame soft Dice; no LFE region auxiliary',sets=c['sets'],monitors=c['monitors'],monitor_steps=sorted(set([0,500,600,735]+[2425*i for i in range(1,6)])),initial=init,R0=str(R0),R0_sha=f.sha(R0),DINO_sha=identity['backbone_sha256'],plan_sha=c['plan_sha'],frames_sha=f.sha(L/'training_frames.json'),historical_initial_sha=f.sha(xy.OUT/'initial.pt'),reused=sum(x['reused'] for x in inventory),missing=sum(not x['reused'] for x in inventory),missing_bytes_estimate=sum(not x['reused'] for x in inventory)*1024*18*31*2,protected_contents_read=False,pretraining='local R0: OPN/STTN 3920 targets/epoch,3 epochs; generic DINO+LoRA frozen at DiffuEraser stage',source_code={str(p):f.sha(p) for p in [Path(__file__),Path(__file__).with_name('visual_fullframe_score.py'),Path(xy.__file__),Path(xy.__file__).with_name('xy_depth_model.py'),Path(xy.__file__).with_name('wide_block_model.py'),Path(xy.__file__).with_name('joint_width_model.py'),Path(xy.__file__).with_name('joint_prediction_model.py'),spatial.__file__ and Path(spatial.__file__),f.ROOT/'pvst_ainpaint_r0_matched_head_v1/head.py']})
 f.freeze(O/'protocol.json',cfg);save('source_identity.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=f.REPO,text=True).strip(),files=cfg['source_code']));write('supervision_pairing.csv',[dict(epoch=i+1,LFE_plan_sha=c['plan_sha'][str(i+1)],visual_plan_sha=f.sha(L/f'plan_epoch{i+1}.json'),unique_frames=19394,updates=2425,tail=2,shared=True) for i in range(5)])
 return cfg,frames,plans

def runtime():
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False;torch.use_deterministic_algorithms(False);torch.backends.cuda.matmul.allow_tf32=False
 assert torch.cuda.is_available(),'CUDA unavailable; no CPU training';torch.ones(1,device='cuda').sum().item()
 return dict(GPU=torch.cuda.get_device_name(),torch=torch.__version__,deterministic_algorithms=False,reason='retain original A CUDA scatter/backward; seeds are paired labels, not exact numerical repeats')
def visual():
 m=spatial.build();cp=torch.load(R0,map_location='cpu',weights_only=True);spatial.load_adaptation(m,cp['adaptation_state']);return m.cuda().eval().requires_grad_(False)
@torch.inference_mode()
def extract(m,q):
 rgb=torch.from_numpy(xy.core.image(q['rgb'],'RGB')).cuda();x=spatial.normalize_pad(rgb)
 with torch.autocast('cuda',dtype=torch.bfloat16):p=spatial.token_grid(m.backbone.forward_features(x),x.shape[-2:])[0]
 return p.cpu()
def cache_prepare(cfg,frames):
 global _INDEX
 _INDEX=f.read(O/'cache_index.json');lookup={q['rgb']:q for q in frames}
 for split in ['calibration','old','expanded']:
  for r in cfg['sets'][split]:lookup.update({q['rgb']:q for q in f.target_rows(r)})
 lookup.update({q['rgb']:q for q in f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/real_plan.json')})
 m=None;start=time.monotonic();count=0
 for i,(rgb,path) in enumerate(_INDEX.items()):
  if not Path(path).exists():
   assert Path(path).resolve().is_relative_to((O/'patch').resolve()),'Missing read-only source cache; do not write back to original source'
   if m is None:m=visual()
   q=lookup[rgb];patch=extract(m,q);f.atomic(path,dict(patch=patch,frame_index=q['frame'],work_hw=HW,dino_padded_hw=PAD));count+=1
  if (i+1)%200==0:log('PATCH PREPARE',i+1,len(_INDEX),'new',count,'seconds',time.monotonic()-start)
 del m;torch.cuda.empty_cache();save('cache_execution.json',dict(seconds=time.monotonic()-start,new=count))
def forward(m,q):
 with torch.autocast('cuda',dtype=torch.bfloat16):return torch.stack(m([frame(q)],[0]))
def update(m,opt,qs):
 m.train();opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic();parts=[];readtime=0
 for q in qs:
  st=time.monotonic();inp=frame(q);g=f.image(q['mask'],True);readtime+=time.monotonic()-st
  with torch.autocast('cuda',dtype=torch.bfloat16):z=m([inp],[0])
  loss=f.old.loss_module().pixel_terms(z,g);(loss.sum()/len(qs)).backward();parts.append(loss.detach().cpu().numpy())
 grads={name:float(p.grad.float().norm()) for name,p in m.named_parameters() if p.requires_grad and p.grad is not None};assert grads and np.isfinite(list(grads.values())).all();norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True));opt.step();torch.cuda.synchronize();v=np.mean(parts,0)
 return dict(frames=len(qs),loss=float(v.sum()),bce=float(v[0]),dice=float(v[1]),LR=opt.param_groups[0]['lr'],gradient=norm,read_seconds=readtime,seconds=time.monotonic()-t,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),gradients=grads,successful_update=True,AMP_skip=False)
def build(s,cfg):
 m=XYDepth();rec=next(q for q in cfg['initial'] if q['seed']==s);assert f.sha(rec['path'])==rec['sha'];m.load_state_dict(torch.load(rec['path'],weights_only=True,map_location='cpu'));m.cuda();return m,torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
@torch.inference_mode()
def observe(m,cfg,folder,step,seen,full=False):
 dest=folder/'observations'/f'{step:05}'
 if (dest/'done.json').exists():return
 groups={k:cfg['monitors'][key] for k,key in [('train64','train64'),('cal64','cal_small'),('old4','old4')]}
 if full:groups['cal460']=[q for r in cfg['sets']['calibration'] for q in f.target_rows(r)]
 rr=[]
 with f.evaluation(m):
  for name,qs in groups.items():
   for q in qs:
    zt=forward(m,q);gt=f.image(q['mask'],True);terms=f.old.loss_module().pixel_terms(zt,gt);z=zt[0].cpu().numpy();g=gt[0].cpu().numpy();met,_=f.old.ex.score(z[None],g[None],0);met.update(loss=float(terms.sum()),bce=float(terms[0]),dice_loss=float(terms[1]));rr.append(dict(group=name,step=step,source=q['source'],clip=q['clip'],frame=q['frame'],seen=int(f.key(q) in seen),**met))
 write(str(dest.relative_to(O)/'frames.csv'),rr)
 from .lfe_fullframe_score import average
 mm=average(rr,['group','source','clip'],['AP','IoU','FPR','recall','loss']);mm=average(mm,['group','source'],['AP','IoU','FPR','recall','loss']);mm=average(mm,['group'],['AP','IoU','FPR','recall','loss']);write(str(dest.relative_to(O)/'macro.csv'),mm)
 for q in mm:log('OBSERVATION_METRICS',folder.name,step,q)
 f.save(dest/'done.json',dict(step=step));log('OBSERVATION',folder.name,step,'saved',len(rr))
def train(cfg,frames,plans,resume):
 global _INDEX
 _INDEX=f.read(O/'cache_index.json');queue=[(p['epoch'],b) for p in plans for b in p['batches']]
 for s in SEEDS:
  folder=O/str(s)/'model';folder.mkdir(parents=True,exist_ok=True)
  if (folder/'complete.json').exists():log('SKIP COMPLETE',s);continue
  m,opt=build(s,cfg);f.stream();step=0;history=[]
  if (folder/'resume.pt').exists():
   assert resume,'existing formal state: use --resume';q=torch.load(folder/'resume.pt',weights_only=False,map_location='cpu');assert q['protocol_sha']==f.sha(O/'protocol.json');m.load_state_dict(q['model']);opt.load_state_dict(q['opt']);step=q['step'];history=q['history'];f.setrng(q['rng'])
  if (folder/'curve.csv').exists() and len(f.csvrows(folder/'curve.csv'))>step:
   pending=len(f.csvrows(folder/'curve.csv'))-step;log('RESUME_REPLAY',s,'restored_step',step,'uncheckpointed_updates',pending)
   with (folder/'resume_events.jsonl').open('a') as h:h.write(json.dumps(dict(restored_step=step,replayed_uncheckpointed_updates=pending))+'\n')
  if step>0 and step%2425==0 and not (folder/f'epoch{step//2425:02}.pt').exists():f.atomic(folder/f'epoch{step//2425:02}.pt',dict(model=m.state_dict(),step=step,epoch=step//2425))
  if history:f.write(folder/'curve.csv',history)
  elif (folder/'curve.csv').exists():(folder/'curve.csv').unlink()
  seen={f.key(frames[j]) for _,b in queue[:step] for j in b}
  if step in cfg['monitor_steps']:observe(m,cfg,folder,step,seen,step>0 and step%2425==0)
  for n,(ep,b) in enumerate(queue,1):
   if n<=step:continue
   rec=update(m,opt,[frames[j] for j in b]);rec.pop('gradients');rec.update(step=n,epoch=ep,keys=[f.key(frames[j]) for j in b]);history.append(rec);seen.update(f.key(frames[j]) for j in b)
   if n%25==0 or n in cfg['monitor_steps']:f.atomic(folder/'resume.pt',dict(model=m.state_dict(),opt=opt.state_dict(),step=n,history=history,rng=f.rng(),protocol_sha=f.sha(O/'protocol.json')))
   f.append_row(folder/'curve.csv',rec);log('BASE_A_FULL',s,'epoch',ep,'step',n,12125,'loss',rec['loss'],'LR',rec['LR'],'seconds',rec['seconds'],'ETA_train_seconds',int(np.mean([r['seconds'] for r in history[-30:]])*(12125-n)))
   if n%2425==0:f.atomic(folder/f'epoch{ep:02}.pt',dict(model=m.state_dict(),step=n,epoch=ep))
   if n in cfg['monitor_steps']:observe(m,cfg,folder,n,seen,n%2425==0)
  f.save(folder/'complete.json',dict(updates=12125,supervised=96970));del m,opt;torch.cuda.empty_cache()
def predictions(cfg):
 global _INDEX
 _INDEX=f.read(O/'cache_index.json')
 for s in SEEDS:
  assert (O/str(s)/'model/complete.json').exists();m=XYDepth().cuda().eval();ck=O/str(s)/'model/epoch05.pt';m.load_state_dict(torch.load(ck,weights_only=True,map_location='cpu')['model'])
  with torch.inference_mode():
   for split in ['calibration','old','expanded','real']:
    groups=cfg['sets'][split] if split!='real' else [{'clip':name,'qs':[q for q in f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/real_plan.json') if q['clip']==name]} for name in sorted({q['clip'] for q in f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/real_plan.json')})]
    for r in groups:
     path=O/str(s)/'predictions'/split/f"{r['clip']}.npz"
     if path.exists():
      with np.load(path) as a:assert str(a['checkpoint_sha'])==f.sha(ck)
      continue
     qs=r['qs'] if split=='real' else f.target_rows(r);zs=[forward(m,q)[0].cpu().numpy() for q in qs];g=np.zeros((len(qs),*HW),bool) if split=='real' else np.stack([xy.core.image(q['mask'],'L')>=128 for q in qs]);path.parent.mkdir(parents=True,exist_ok=True)
     with path.with_suffix('.tmp').open('wb') as h:np.savez(h,z=np.stack(zs),gt=g,frame=np.array([q['frame'] for q in qs]),checkpoint_sha=f.sha(ck))
     path.with_suffix('.tmp').replace(path);log('PREDICTION',s,split,r['clip'],len(qs))
  del m;torch.cuda.empty_cache()

def smoke(cfg,frames,plans):
 global _INDEX
 start=time.monotonic();_INDEX=f.read(O/'cache_index.json');rt=runtime();row=next(q for q in frames if Path(_INDEX[q['rgb']]).exists());v=visual();parameter_counts=dict(frozen_DINO_LoRA=sum(p.numel() for p in v.backbone.parameters()),unused_official_head=sum(p.numel() for p in v.head.parameters()),DINO_trainable=sum(p.numel() for p in v.backbone.parameters() if p.requires_grad));fresh=extract(v,row);cached=frame(row)['patch_grid'];diff=float((fresh.float()-cached.float()).abs().max());assert torch.allclose(fresh.float(),cached.float(),atol=.03125,rtol=.005),diff;del v;torch.cuda.empty_cache()
 # Pixel/metric parity reuses independently recomputed LFE audit and current packet keys.
 audit=f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/metrics_execution.json');assert audit['max_abs_metric_difference']<1e-10
 bs=[[frames[j] for j in plans[0]['batches'][0]],[frames[j] for j in plans[0]['batches'][-1]]];infos=[]
 for s in SEEDS:
  m,opt=build(s,cfg);initial={k:v.cpu().clone() for k,v in m.state_dict().items()}
  # Only short-smoke selected missing frozen patches are generated, never full cache preparation.
  for qs in bs:
   missing=[q for q in qs if not Path(_INDEX[q['rgb']]).exists()]
   if missing:
    v=visual()
    for q in missing:
     assert Path(_INDEX[q['rgb']]).resolve().is_relative_to((O/'patch').resolve()),'read-only source cache missing'
     f.atomic(_INDEX[q['rgb']],dict(patch=extract(v,q),frame_index=q['frame'],work_hw=HW,dino_padded_hw=PAD))
    del v;torch.cuda.empty_cache()
   rec=update(m,opt,qs);assert all(any(k.startswith(prefix) and val>0 for k,val in rec['gradients'].items()) for prefix in ['local.','pool_score.','spatial.','pixel.']);rec.pop('gradients');infos.append(dict(seed=s,**rec))
  st=f.rng();m.eval();
  with torch.inference_mode():before=forward(m,row).clone()
  f.atomic(O/'smoke'/f'{s}.pt',dict(model=m.state_dict(),opt=opt.state_dict(),rng=f.rng()))
  n,no=build(s,cfg);saved=torch.load(O/'smoke'/f'{s}.pt',weights_only=False,map_location='cpu');n.load_state_dict(saved['model']);no.load_state_dict(saved['opt']);n.eval()
  with torch.inference_mode():after=forward(n,row);repeat=forward(m,row)
  err=float((before-after).abs().max());noise=float((before-repeat).abs().max());log('RESTORE',s,'max_abs',err,'repeat_noise',noise);assert all(torch.equal(v.cpu(),saved['model'][k]) for k,v in n.state_dict().items());assert torch.allclose(before,after,atol=1/128,rtol=.005);infos.append(dict(seed=s,restore_max_abs=err,repeat_noise=noise,state_tensors_exact=True));r0=f.rng();
  with f.evaluation(n):forward(n,row)
  r1=f.rng();assert torch.equal(r0['cpu'],r1['cpu']) and all(torch.equal(a,b) for a,b in zip(r0['cuda'],r1['cuda']));assert all(torch.equal(v,initial[k]) for k,v in model_init(s).state_dict().items())
  small=dict(cfg,monitors={k:[row] for k in ['train64','cal_small','old4']});observe(n,small,O/'smoke'/f'observe_{s}',0,set());assert not n.training
  del m,opt,n,no;torch.cuda.empty_cache()
 save('smoke.json',dict(status='PASSED',seconds=time.monotonic()-start,protocol_sha=f.sha(O/'protocol.json'),runtime=rt,parameter_counts=parameter_counts,online_cache_max_abs=diff,discarded_updates=4,updates=infos,identity='RGB plus frozen patch only; no GT in model frame; full pixels and tail verified',metric_replay=audit))
 log('SMOKE PASSED',infos)
def main():
 a=argparse.ArgumentParser();a.add_argument('--resume',action='store_true');a.add_argument('--smoke',action='store_true');a.add_argument('--prepare-only',action='store_true');a.add_argument('--summary-only',action='store_true');args=a.parse_args();t=time.monotonic();cfg,frames,plans=prepare()
 if args.prepare_only:return
 if args.summary_only:
  from .visual_fullframe_score import summarize
  summarize(cfg);return
 if args.smoke:smoke(cfg,frames,plans);return
 assert f.read(O/'smoke.json')['status']=='PASSED' and f.read(O/'smoke.json')['protocol_sha']==f.sha(O/'protocol.json');rt=runtime();save('runtime.json',rt);log('RUNTIME',rt);cache_prepare(cfg,frames);train(cfg,frames,plans,args.resume);predictions(cfg)
 from .visual_fullframe_score import summarize
 summarize(cfg);save('complete.json',dict(status='COMPLETE',seconds=time.monotonic()-t,exit_code=0))
if __name__=='__main__':main()
