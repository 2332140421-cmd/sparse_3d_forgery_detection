"""Five-epoch full legal-frame LFE training, then original-budget frozen fusion."""
import argparse, contextlib, csv, hashlib, json, math, os, random, shutil, subprocess, time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from . import learnable_forensic_run as old
from .learnable_forensic_encoder import ForensicEncoder,Readout,region_loss
REPO=Path(__file__).resolve().parents[2];ROOT=old.ROOT
OUT=ROOT/'pvst_msfcl_lfe_fullframe_v1';PRIOR=ROOT/'pvst_msfcl_learnable_forensic_encoder_v1';STABLE=ROOT/'pvst_msfcl_lfe_stability_v1'
RELAY=ROOT/'pvst_diffueraser_relayformer_preparation_v1';STREAM=20261218

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sig(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def freeze(p,x):
 x=json.loads(json.dumps(x,ensure_ascii=False))
 if Path(p).exists():assert read(p)==x, f'frozen artifact changed: {p}'
 else:save(p,x)
def atomic(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');torch.save(x,t);t.replace(p)
def write(p,rows):
 if not rows:return
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
 with t.open('w') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 t.replace(p)
def csvrows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def append_row(p,row):
 p=Path(p);exists=p.exists()
 with p.open('a') as f:
  w=csv.DictWriter(f,fieldnames=list(row));
  if not exists:w.writeheader()
  w.writerow(row)
def log(*x):print(*x,flush=True)
def target_rows(r):
 paths=dict(r['frames'])
 return [dict(source=r['source'],clip=r['clip'],frame=i,rgb=paths[i],mask=m) for i,m in sorted((int(k),v) for k,v in r['targets'].items())]
def key(q):return (q['clip'],int(q['frame']))
def rng():return dict(py=random.getstate(),np=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def setrng(r):
 random.setstate(r['py']);np.random.set_state(r['np']);torch.set_rng_state(r['cpu'])
 if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])
def stream(s=STREAM):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
@contextlib.contextmanager
def evaluation(m):
 state=rng();modes={x:x.training for x in m.modules()}
 try:
  m.eval()
  with torch.inference_mode():yield
 finally:
  for x,mode in modes.items():x.training=mode
  setrng(state)
def image(p,mask=False,device='cuda'):
 with Image.open(p) as im:
  assert im.size==(432,240),(p,im.size)
  a=np.array(im.convert('L' if mask else 'RGB'),copy=True)
 return torch.from_numpy(a>=128)[None].to(device) if mask else torch.from_numpy(a).permute(2,0,1)[None].to(device).float()/255

def mixed_plan(frames,epoch):
 order=list(range(len(frames)));random.Random(STREAM+epoch).shuffle(order);swaps=0
 for start in range(0,len(order),8):
  seen=set()
  for i in range(start,min(start+8,len(order))):
   if frames[order[i]]['source'] in seen:
    j=next((j for j in range(start+8,len(order)) if frames[order[j]]['source'] not in seen),None)
    if j is not None:order[i],order[j]=order[j],order[i];swaps+=1
   seen.add(frames[order[i]]['source'])
 assert sorted(order)==list(range(len(frames)))
 batches=[order[i:i+8] for i in range(0,len(order),8)]
 stats=dict(epoch=epoch,frames=len(order),unique_frames=len(set(order)),missing=0,repeats=0,updates=len(batches),tail=len(batches[-1]),swaps=swaps,source_count_distribution=dict(sorted(Counter(len({frames[j]['source'] for j in b}) for b in batches).items())),largest_clip_share=max(Counter(frames[j]['clip'] for j in order).values())/len(order))
 return dict(epoch=epoch,batches=batches,coverage=stats)

def audit_data():
 OUT.mkdir(exist_ok=True);before=time.monotonic();p=read(PRIOR/'protocol.json');full=read(RELAY/'protocol.json');stable=read(STABLE/'protocol.json')
 assert read(STABLE/'complete.json')['status']=='COMPLETE'
 for f,h in p['code'].items():assert sha(f)==h, f'original source drift {f}'
 assert {r['source'] for r in p['sets']['train']}=={r['source'] for r in full['sets']['train']}
 roles=[{r['source'] for r in p['sets'][s]} for s in ['train','calibration','old','expanded']]+[set(p['protected_sources'])]
 assert sum(map(len,roles))==len(set.union(*roles))
 assert len(roles[0])==237 and len(p['sets']['train'])==245
 dep=dict(original=sha(PRIOR/'protocol.json'),full_inventory=sha(RELAY/'protocol.json'),stable=sha(STABLE/'protocol.json'))
 if (OUT/'data_audit.json').exists():
  a=read(OUT/'data_audit.json');assert a['inputs']==dep
  frames=read(OUT/'training_frames.json')
  for q in frames:
   for tag in ['rgb','mask']:
    st=Path(q[tag]).stat();assert [st.st_size,st.st_mtime_ns]==q[tag+'_stat'], f'changed input {q[tag]}'
  return p,stable,frames
 frames=[];excluded=[];cliprows=[]
 byclip={r['clip']:r for r in full['sets']['train']}
 for n,orig in enumerate(p['sets']['train']):
  r=byclip[orig['clip']];assert r['source']==orig['source'];masks=r['relay_masks'];raw=dict(r['frames']);start=len(frames)
  assert len(raw)==len(r['frames']), 'duplicate raw frame IDs'
  for i,rgb in sorted(raw.items()):
   mask=masks.get(str(i));reason=None
   if mask is None:reason='missing aligned mask in full inventory'
   else:
    # Identity comes from the existing source/clip crosswalk; verify original frame numbers.
    assert int(Path(rgb).stem)==i and int(Path(mask).stem)==i, f'ambiguous frame mapping {rgb} {mask}'
    try:
     with Image.open(rgb) as im:
      if im.size!=(432,240):reason='RGB size differs from original LFE grid'
      a=np.array(im.convert('RGB'));im.load()
     with Image.open(mask) as im:
      if im.size!=(432,240):reason='mask size differs from RGB grid'
      g=np.array(im.convert('L'))>=128;im.load()
    except (OSError,ValueError) as e:reason='decode failure: '+repr(e)
   if reason:excluded.append(dict(source=r['source'],clip=r['clip'],frame=i,reason=reason));continue
   q=dict(source=r['source'],clip=r['clip'],frame=i,rgb=rgb,mask=mask,foreground=int(g.sum()),pixels=int(g.size),empty_GT=not bool(g.any()),gt_sha=hashlib.sha256(g.tobytes()).hexdigest())
   for tag in ['rgb','mask']:
    st=Path(q[tag]).stat();q[tag+'_stat']=[st.st_size,st.st_mtime_ns]
   frames.append(q)
  rr=frames[start:];assert rr, f'no valid frame {r["clip"]}'
  cliprows.append(dict(source=r['source'],clip=r['clip'],candidate=len(raw),legal=len(rr),excluded=len(raw)-len(rr),empty_GT=sum(q['empty_GT'] for q in rr),foreground=sum(q['foreground'] for q in rr),pixels=sum(q['pixels'] for q in rr),foreground_fraction=sum(q['foreground'] for q in rr)/sum(q['pixels'] for q in rr)))
  if (n+1)%20==0:log('DATA AUDIT',n+1,245,'legal',len(frames))
 assert len({key(q) for q in frames})==len(frames)
 legal={key(q):q for q in frames}
 for r in p['sets']['train']:
  for q in target_rows(r):assert key(q) in legal and q['mask']==legal[key(q)]['mask'], 'old readout/monitor target excluded; resolve before release'
 # Recheck fixed scoring support against original archived GT, without protected-video reads.
 support=[]
 for split in ['calibration','old','expanded']:
  for r in p['sets'][split]:
   with np.load(PRIOR/'base_A'/split/f"{r['clip']}.npz") as a:
    qs=target_rows(r);assert list(a['frame'])==[q['frame'] for q in qs]
    for k,q in enumerate(qs):assert np.array_equal(image(q['mask'],True,'cpu')[0].numpy(),a['gt'][k]);assert Path(q['rgb']).exists()
   support.append(dict(split=split,source=r['source'],clip=r['clip'],frames=len(qs),GT_and_keys_match=True))
 sources=[]
 for name in sorted({q['source'] for q in frames}):
  rs=[q for q in frames if q['source']==name];sources.append(dict(source=name,clips=len({q['clip'] for q in rs}),legal=len(rs),empty_GT=sum(q['empty_GT'] for q in rs),foreground=sum(q['foreground'] for q in rs),pixels=sum(q['pixels'] for q in rs),foreground_fraction=sum(q['foreground'] for q in rs)/sum(q['pixels'] for q in rs)))
 save(OUT/'training_frames.json',frames);write(OUT/'data_clips.csv',cliprows);write(OUT/'data_sources.csv',sources);write(OUT/'scoring_support.csv',support)
 if excluded:write(OUT/'excluded_frames.csv',excluded)
 save(OUT/'data_audit.json',dict(inputs=dep,train_sources=len(sources),clips=len(cliprows),candidate=sum(r['candidate'] for r in cliprows),legal=len(frames),excluded=excluded,empty_GT=sum(q['empty_GT'] for q in frames),foreground=sum(q['foreground'] for q in frames),pixels=sum(q['pixels'] for q in frames),old_supervised_unique=1960,additional_unique=len(frames)-1960,protected_source_count=len(p['protected_sources']),protected_clips=read(ROOT/'pvst_ainpaint_diffueraser_wide_block_v1/protocol.json')['totals']['protected_test']['videos'],protected_video_contents_read=False,alignment='existing full-inventory original-video/clip/frame crosswalk, equal RGB/mask geometry, original targets GT equality; no new semantic review',seconds=time.monotonic()-before))
 return p,stable,frames

def prepare():
 p,stable,frames=audit_data();plans=[mixed_plan(frames,e) for e in range(1,6)]
 for plan in plans:freeze(OUT/f'plan_epoch{plan["epoch"]}.json',plan)
 up=len(plans[0]['batches']);monitor=sorted(set([0,500,600,735]+list(range(1000,up*5,500))+[e*up for e in range(1,6)]))
 init=[]
 for s in [17,29]:
  rec=next(q for q in stable['initial'] if q['seed']==s);assert sha(rec['file'])==rec['sha256'];init.append(rec)
 assert sha(p['base_A'])==p['base_sha']
 reuse=[]
 for s in [17,29]:
  q=torch.load(PRIOR/str(s)/'A_ONLY/epoch03.pt',weights_only=True,map_location='cpu');assert q['step']==735
  # The formal A_ONLY implementation replaces all forensic inputs after projection.
  assert 'if not self.forensic:f=torch.zeros_like(f);mapped=torch.zeros_like(mapped)' in Path(old.__file__).with_name('learnable_forensic_encoder.py').read_text()
  reuse.append(dict(seed=s,initial_sha=sha(PRIOR/str(s)/'readout_initial.pt'),A_ONLY_weight_sha=sha(PRIOR/str(s)/'A_ONLY/epoch03.pt'),reason='same frozen BASE_A, original readout init/targets/orders/loss/optimizer/budget; all forensic fields masked; unchanged original readout backend used'))
 base=dict(seeds=[17,29],epochs=5,batch=8,lr=p['lr'],weight_decay=p['weight_decay'],clip=p['clip'],region_weight=.25,precision='FP32',augmentation='none',scheduler=None,AMP=False,initial=init,stream=STREAM,frames=len(frames),updates_per_epoch=up,updates=up*5,supervised=len(frames)*5,sets=p['sets'],orders=p['orders'],monitors=stable['monitors'],monitor_steps=monitor,base_A=p['base_A'],base_sha=p['base_sha'],readout_epochs=3,readout_updates=735,readout_supervised=5880,readout_reuse=reuse,readout_backend='original nondeterministic backend, original FP32/TF32; independent encoder deterministic as stability v1',normalization=None,protected_sources=p['protected_sources'],model_parameters=9170982,readout_parameters=4753,preview_rule='first target of first lexical old clip, D09, first lexical expanded clip; both seeds',checkpoint_interval=25,inputs={'data_audit_sha':sha(OUT/'data_audit.json'),'training_frames_sha':sha(OUT/'training_frames.json'),'prior_protocol_sha':sha(PRIOR/'protocol.json'),'stable_protocol_sha':sha(STABLE/'protocol.json')},plan_sha={str(e):sha(OUT/f'plan_epoch{e}.json') for e in range(1,6)},code={str(f):sha(f) for f in [Path(__file__),Path(__file__).with_name('lfe_fullframe_score.py'),Path(old.__file__),Path(old.__file__).with_name('learnable_forensic_encoder.py'),ROOT/'pvst_ainpaint_r0_matched_head_v1/head.py']})
 freeze(OUT/'protocol.json',base);write(OUT/'epoch_coverage.csv',[{**plan['coverage'],'source_count_distribution':json.dumps(plan['coverage']['source_count_distribution'])} for plan in plans]);write(OUT/'LR_plan.csv',[dict(point=point,step=step,lr=base['lr']) for point,step in [('first',1),('old_update_reference',735)]+[(f'epoch{e}',e*up) for e in range(1,6)]])
 save(OUT/'source_identity.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),files=base['code']))
 return base,frames,plans

def runtime(deterministic=True):
 torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=deterministic;torch.use_deterministic_algorithms(deterministic)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU training fallback')
 x=torch.ones(2,device='cuda');assert float((x+x).sum())==4;torch.cuda.synchronize()
 return dict(GPU=torch.cuda.get_device_name(),torch=torch.__version__,deterministic=deterministic,matmul_TF32=False,cudnn_TF32=True,FP32=True)
def build(cfg,s):
 state=rng();torch.manual_seed(s);m=ForensicEncoder().cuda();setrng(state);rec=next(r for r in cfg['initial'] if r['seed']==s);assert sha(rec['file'])==rec['sha256'];m.load_state_dict(torch.load(rec['file'],weights_only=True,map_location='cpu'))
 return m,torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
def batch_update(m,opt,qs,micro):
 m.train();opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic();vals=[];read_time=0
 for lo in range(0,len(qs),micro):
  part=qs[lo:lo+micro];t=time.monotonic();x=torch.cat([image(q['rgb']) for q in part]);g=torch.cat([image(q['mask'],True) for q in part]);torch.cuda.synchronize();read_time+=time.monotonic()-t
  out=m(x);terms=old.loss_module().pixel_terms(out['logits'],g);lr=region_loss(out['region_logits'],g);loss=terms.sum()+.25*lr
  if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite loss')
  (loss*(len(part)/len(qs))).backward();vals.append((len(part),float(terms[0].detach()),float(terms[1].detach()),float(lr.detach())));del out,x,g
 grads={}
 for name,prefix in [('residual','residual.'),('pool','pool.'),('pixel','pixel.'),('region','region.')]:
  gg=[p.grad.float().square().sum() for n,p in m.named_parameters() if n.startswith(prefix) and p.grad is not None];grads[name]=float(torch.stack(gg).sum().sqrt())
 norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1))
 if not math.isfinite(norm):raise FloatingPointError('nonfinite gradient')
 opt.step();torch.cuda.synchronize();v=np.sum([np.array(row[1:])*row[0] for row in vals],axis=0)/len(qs)
 return dict(frames=len(qs),micro=micro,sources=len({q['source'] for q in qs}),keys=';'.join(f"{q['clip']}:{q['frame']}" for q in qs),foreground=sum(q['foreground'] for q in qs),pixels=sum(q['pixels'] for q in qs),BCE=v[0],Dice_loss=v[1],region=v[2],loss=v[0]+v[1]+.25*v[2],gradient=norm,gradient_modules=grads,lr=opt.param_groups[0]['lr'],AMP_skipped=0,NaN=0,Inf=0,seconds=time.monotonic()-start,read_seconds=read_time,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
def dump(folder,m,opt,step,history):atomic(folder/'resume.pt',dict(model=m.state_dict(),opt=opt.state_dict(),step=step,history=history,rng=rng(),protocol_sha=sha(OUT/'protocol.json'),scheduler=None,scaler=None))

def observe(m,cfg,folder,step,seen,full=False,small=False):
 begin=time.monotonic();dest=folder/'observations'/f'{step:05}';dest.mkdir(parents=True,exist_ok=True);groups={k:cfg['monitors'][k] for k in ['train64','cal_small','old4']}
 if full:groups['cal_full']=[q for r in cfg['sets']['calibration'] for q in target_rows(r)]
 if small:groups={k:rs[:1] for k,rs in groups.items()}
 rows=[]
 with evaluation(m):
  for name,rs in groups.items():
   for j,q in enumerate(rs):
    x=image(q['rgb']);g=image(q['mask'],True);out=m(x);terms=old.loss_module().pixel_terms(out['logits'],g);reg=region_loss(out['region_logits'],g);z=out['logits'][0].cpu().numpy();gt=g[0].cpu().numpy();met,_=old.ex.score(z[None],gt[None],0)
    rows.append(dict(group=name,step=step,source=q['source'],clip=q['clip'],frame=q['frame'],seen=int(key(q) in seen),lr=cfg['lr'],loss=float(terms.sum()+.25*reg),**met))
    if (j+1)%128==0:log('OBSERVE',folder.name,step,name,j+1,len(rs))
 write(dest/'frames.csv',rows);save(dest/'done.json',dict(step=step,seconds=time.monotonic()-begin));log('OBSERVE DONE',folder.name,step,time.monotonic()-begin)

def train_encoders(cfg,frames,plans,resume):
 smoke=read(OUT/'smoke.json');assert smoke['status']=='PASSED' and smoke['protocol_sha']==sha(OUT/'protocol.json');micro=smoke['microbatch'];rt=runtime();save(OUT/'runtime.json',rt)
 queue=[(ep['epoch'],b) for ep in plans for b in ep['batches']];up=cfg['updates_per_epoch']
 for s in [17,29]:
  folder=OUT/str(s)/'encoder';folder.mkdir(parents=True,exist_ok=True)
  if (folder/'complete.json').exists():log('SKIP ENCODER',s);continue
  m,opt=build(cfg,s);stream();step=0;history=[]
  if (folder/'resume.pt').exists():
   assert resume,'existing formal state needs --resume';q=torch.load(folder/'resume.pt',weights_only=False,map_location='cpu');assert q['protocol_sha']==sha(OUT/'protocol.json');m.load_state_dict(q['model']);opt.load_state_dict(q['opt']);step=q['step'];history=q['history'];setrng(q['rng'])
  if (folder/'curve.csv').exists():
   old_rows=csvrows(folder/'curve.csv');pending=max(0,len(old_rows)-step)
   if pending:
    assert resume,'uncheckpointed prior execution: require --resume'
    log('RESUME REPLAY',s,pending,'uncheckpointed updates; logical budget unchanged')
    with (folder/'resume_events.jsonl').open('a') as f:f.write(json.dumps(dict(restored_step=step,replayed_updates=pending))+'\n')
   if history:write(folder/'curve.csv',history)
   else:(folder/'curve.csv').unlink()
  seen={key(frames[j]) for _,b in queue[:step] for j in b}
  if step%up==0 and step>0 and not (folder/f'epoch{step//up:02}.pt').exists():atomic(folder/f'epoch{step//up:02}.pt',dict(model=m.state_dict(),step=step))
  if step in cfg['monitor_steps'] and not (folder/'observations'/f'{step:05}'/'done.json').exists():observe(m,cfg,folder,step,seen,full=step>0 and step%up==0)
  for n,(ep,b) in enumerate(queue,1):
   if n<=step:continue
   try:rec=batch_update(m,opt,[frames[j] for j in b],micro)
   except Exception as exc:save(folder/'failure.json',dict(step=n,successful=n-1,error=repr(exc)));raise
   seen.update(key(frames[j]) for j in b);rec.update(step=n,epoch=ep,successful_updates=n,supervised=sum(r['frames'] for r in history)+len(b));history.append(rec)
   # Save loss/progress every update; checkpoint every 25 updates/observation or epoch to bound I/O.
   # Uncheckpointed completed updates are replayed deterministically after interruption and are explicitly logged.
   if n%25==0 or n in cfg['monitor_steps'] or n==cfg['updates']:dump(folder,m,opt,n,history)
   append_row(folder/'curve.csv',rec)
   eta=np.mean([r['seconds'] for r in history[-50:]])*(cfg['updates']-n);log('ENCODER',s,'epoch',ep,'step',n,'/',cfg['updates'],'loss',rec['loss'],'lr',rec['lr'],'seconds',rec['seconds'],'ETA_update_seconds',round(eta))
   if n%up==0:atomic(folder/f'epoch{ep:02}.pt',dict(model=m.state_dict(),step=n))
   if n in cfg['monitor_steps']:observe(m,cfg,folder,n,seen,full=n%up==0)
  save(folder/'complete.json',dict(updates=cfg['updates'],supervised=cfg['supervised']));del m,opt;torch.cuda.empty_cache()

def bind_base_and_readout(cfg):
 # Read-only links to exact same BASE_A inputs and A_ONLY predictions; never write original directory.
 dest=OUT/'base_A'
 if not dest.exists():dest.symlink_to(PRIOR/'base_A',target_is_directory=True)
 for s in [17,29]:
  folder=OUT/str(s);folder.mkdir(exist_ok=True)
  for name in ['readout_initial.pt','A_ONLY/epoch03.pt','A_ONLY/resume.pt']:
   d=folder/name;d.parent.mkdir(parents=True,exist_ok=True)
   if not d.exists():shutil.copy2(PRIOR/str(s)/name,d)
  for arm in ['BASE_A','A_ONLY']:
   for split in ['calibration','old','expanded']:
    d=folder/'predictions'/arm/split;d.parent.mkdir(parents=True,exist_ok=True)
    if not d.exists():d.symlink_to(PRIOR/str(s)/'predictions'/arm/split,target_is_directory=True)

@torch.inference_mode()
def frozen_cache(cfg,s):
 folder=OUT/str(s);ckpt=folder/'encoder/epoch05.pt'
 if (folder/'frozen/complete.json').exists():
  assert read(folder/'frozen/identity.json')['encoder_sha']==sha(ckpt);log('SKIP FROZEN CACHE',s);return
 model=ForensicEncoder().cuda();model.load_state_dict(torch.load(ckpt,weights_only=True,map_location='cpu')['model']);model.eval().requires_grad_(False);identity=dict(encoder=str(ckpt),encoder_sha=sha(ckpt),BASE_A_sha=cfg['base_sha'],model_sha=cfg['code'][str(Path(old.__file__).with_name('learnable_forensic_encoder.py'))],dtype='float32',normalization=None)
 freeze(folder/'frozen/identity.json',identity)
 for split,rs in cfg['sets'].items():
  for n,r in enumerate(rs):
   p=folder/'frozen'/split/f"{r['clip']}.npz";p.parent.mkdir(parents=True,exist_ok=True)
   if p.exists():continue
   zs=[];rel=[];gs=[];fs=[]
   for q in target_rows(r):
    out=model(image(q['rgb']));zs.append(out['logits'][0].cpu().numpy());rel.append(out['F_rel'][0].float().cpu().numpy());gs.append(image(q['mask'],True,'cpu')[0].numpy());fs.append(q['frame'])
   with np.load(PRIOR/'base_A'/split/f"{r['clip']}.npz") as a:assert np.array_equal(a['frame'],fs) and np.array_equal(a['gt'],gs)
   tmp=p.with_suffix('.tmp')
   with tmp.open('wb') as f:np.savez(f,z=np.stack(zs),rel=np.stack(rel),gt=np.stack(gs),frame=np.array(fs),encoder_sha=np.array(identity['encoder_sha']))
   tmp.replace(p);log('FROZEN CACHE',s,split,n+1,len(rs))
 save(folder/'frozen/complete.json',dict(encoder_sha=identity['encoder_sha'],packets=sum(map(len,cfg['sets'].values())),frames=sum(len(rr['targets']) for rs in cfg['sets'].values() for rr in rs)));del model;torch.cuda.empty_cache()

def finish(cfg,resume):
 bind_base_and_readout(cfg)
 for s in [17,29]:frozen_cache(cfg,s)
 # Exact original readout training function; A_ONLY restored at step735 and skipped.
 runtime(False)
 old.O=OUT
 for s in [17,29]:
  folder=OUT/str(s)/'A_FORENSIC'
  if (folder/'complete.json').exists():continue
  if (folder/'resume.pt').exists() and not resume:raise RuntimeError('readout exists: require --resume')
  previous_log=old.log
  def progress(*args):
   previous_log(*args)
   if args and args[0]=='READOUT' and isinstance(args[-1],dict):
    rec=args[-1];previous_log('READOUT LR',cfg['lr'],'ETA_seconds',round((735-rec['step'])*rec['seconds']))
  try:
   old.log=progress;old.train_readouts(s,cfg)
  finally:old.log=previous_log
  save(folder/'complete.json',dict(updates=735,supervised=5880))
 for s in [17,29]:
  marker=OUT/str(s)/'predictions_complete.json'
  expected=dict(encoder_sha=sha(OUT/str(s)/'encoder/epoch05.pt'),head_sha=sha(OUT/str(s)/'A_FORENSIC/epoch03.pt'),BASE_A_sha=cfg['base_sha'])
  if marker.exists():assert read(marker)==expected
  else:old.predictions(s,cfg);save(marker,expected)
 from .lfe_fullframe_score import summarize
 summarize(cfg)

def smoke(cfg,frames,plans):
 runtime();records=[];folder=OUT/'smoke';folder.mkdir(exist_ok=True);micro=8
 for candidate in [8,4,2,1]:
  try:
   m,opt=build(cfg,17);stream();r=batch_update(m,opt,[frames[j] for j in plans[0]['batches'][0]],candidate);records.append(dict(test='parallel_fit',candidate=candidate,**r));micro=candidate;break
  except torch.cuda.OutOfMemoryError as exc:
   records.append(dict(test='OOM',candidate=candidate,error=str(exc)));del m,opt;torch.cuda.empty_cache()
 else:raise RuntimeError('no batch=8 equivalent execution fits')
 # Normal and tail updates for both archived initializations, and one repeat/restore path.
 states=[]
 for s in [17,29]:
  if s!=17:del m,opt;torch.cuda.empty_cache();m,opt=build(cfg,s);stream();records.append(dict(test='normal',seed=s,**batch_update(m,opt,[frames[j] for j in plans[0]['batches'][0]],micro)))
  before=rng();observe(m,cfg,folder/f'W{s}',1,set(),small=True);after=rng();assert torch.equal(before['cpu'],after['cpu']) and all(torch.equal(a,b) for a,b in zip(before['cuda'],after['cuda'],strict=True))
  dump(folder/f'W{s}',m,opt,1,[])
  records.append(dict(test='tail',seed=s,**batch_update(m,opt,[frames[j] for j in plans[0]['batches'][-1]],micro)))
  if s==17:states=[{k:v.cpu().clone() for k,v in m.state_dict().items()}]
 # Reconstruct W17 after first update, then same tail, exact deterministic resume check.
 del m,opt;torch.cuda.empty_cache();m,opt=build(cfg,17);q=torch.load(folder/'W17/resume.pt',map_location='cpu',weights_only=False);m.load_state_dict(q['model']);opt.load_state_dict(q['opt']);setrng(q['rng']);rec=batch_update(m,opt,[frames[j] for j in plans[0]['batches'][-1]],micro);records.append(dict(test='restored_tail',seed=17,**rec));err=max(float((v.cpu()-states[0][k]).abs().max()) for k,v in m.state_dict().items());assert err==0
 m.eval().requires_grad_(False)
 with torch.inference_mode():
  qs=[frames[j] for j in plans[0]['batches'][0][:2]];x=torch.cat([image(q['rgb']) for q in qs]);out=m(x);g=torch.cat([image(q['mask'],True) for q in qs]);z=out['logits'].detach();rel=out['F_rel'].detach();assert all(not p.requires_grad for p in m.parameters())
  np.savez(folder/'frozen_roundtrip.npz',z=z.cpu().numpy(),rel=rel.cpu().numpy(),gt=g.cpu().numpy(),frame=np.array([q['frame'] for q in qs]))
 # Genuine frozen readout graph; clone inference tensors outside inference_mode before backward.
 z=z.clone();rel=rel.clone();g=g.clone();heads=[]
 for use in [False,True]:
  h=Readout(use).cuda();h.load_state_dict(torch.load(PRIOR/'17/readout_initial.pt',weights_only=True,map_location='cpu'));a=z.clone()
  with torch.no_grad():torch.testing.assert_close(h(a,z,rel),a,rtol=0,atol=0)
  op=torch.optim.AdamW(h.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);op.zero_grad(set_to_none=True);loss=old.pixel(h(a,z,rel),g);loss.backward();assert torch.isfinite(h.net[-1].weight.grad).all() and h.net[-1].weight.grad.norm()>0;op.step();heads.append(dict(forensic=use,gradient=float(h.net[-1].weight.grad.norm())))
 assert all(p.grad is None for p in m.parameters()) or all(not p.requires_grad for p in m.parameters())
 # Readout A_ONLY invariant to all forensic inputs with a trained parameter state.
 h0=Readout(False).cuda();h0.load_state_dict(torch.load(PRIOR/'17/A_ONLY/epoch03.pt',weights_only=True,map_location='cpu')['model']);h0.eval()
 with torch.inference_mode():torch.testing.assert_close(h0(z,z,rel),h0(z,z*17,rel*0),rtol=0,atol=0)
 save(OUT/'smoke.json',dict(status='PASSED',microbatch=micro,effective_batch=8,resume_parameter_error=err,records=records,readout=heads,protocol_sha=sha(OUT/'protocol.json'),formal_started=False));log('SMOKE PASSED; formal not started',micro)

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--summary',action='store_true');a=p.parse_args();torch.set_num_threads(4)
 cfg,frames,plans=prepare()
 if a.prepare:return
 if a.summary:
  from .lfe_fullframe_score import summarize
  summarize(cfg);return
 if a.smoke:smoke(cfg,frames,plans);return
 if (OUT/'complete.json').exists():log('COMPLETE; no repeat training/inference; --summary for CPU report');return
 started=time.monotonic();code=1
 try:
  train_encoders(cfg,frames,plans,a.resume);finish(cfg,a.resume);code=0
 finally:
  rec=dict(seconds=time.monotonic()-started,exit_code=code,resume=a.resume,timestamp=time.time())
  with (OUT/'formal_invocations.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
  if code==0:
   history=[json.loads(line) for line in (OUT/'formal_invocations.jsonl').read_text().splitlines()]
   with (OUT/'report.md').open('a') as f:f.write(f"\n\n实际正式入口累计计时（含失败/恢复尝试）{sum(q['seconds'] for q in history):.2f}秒，本次退出码0；外层日志管道实际退出码另见启动日志同名.exit_code。\n")
if __name__=='__main__':main()
