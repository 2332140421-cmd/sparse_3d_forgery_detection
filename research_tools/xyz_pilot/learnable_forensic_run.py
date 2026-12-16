"""Paired single-frame forensic learning and frozen BASE_A score complementarity."""
import sys,argparse,time,json,random,hashlib,importlib.util,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from .learnable_forensic_encoder import ForensicEncoder,Readout,region_loss
from . import expanded_v2 as ex
v2=ex.v2
ROOT=v2.OUT.parent;O=ROOT/'pvst_msfcl_learnable_forensic_encoder_v1'
def read(p):return json.loads(p.read_text())
def save(p,d):v2.core.save(p,d)
def write(p,rows):
 if rows:
  with p.open('w') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def atomic(p,x):v2.core.atomic_torch(p,x)
def log(*x):print(*x,flush=True)
def seed(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def rgb(p):return torch.from_numpy(v2.core.image(p,'RGB')).permute(2,0,1)[None].cuda().float()/255
def gt(p):return torch.from_numpy(v2.core.image(p,'L')>=128)[None].cuda()
def pixel(z,g):return loss_module().pixel_terms(z,g).sum()
_LOSS=None
def loss_module():
 global _LOSS
 if _LOSS is None:
  spec=importlib.util.spec_from_file_location('matched_loss',ROOT/'pvst_ainpaint_r0_matched_head_v1/head.py');_LOSS=importlib.util.module_from_spec(spec);spec.loader.exec_module(_LOSS)
 return _LOSS

def plan():
 O.mkdir(exist_ok=True)
 p=read(v2.OUT/'protocol.json');m=read(ex.OUT/'manifest.json');cfg=read(v2.OUT/'config.json')
 assert all(v2.core.digest(Path(f))==h for f,h in cfg['code'].items())
 sets=dict(train=p['sets']['train'],calibration=p['sets']['calibration'],old=m['old'],expanded=m['expanded'])
 roles=[{r['source'] for r in sets[k]} for k in sets]+[set(p['protected_sources'])]
 assert list(map(len,roles[:4]))==[237,8,8,8] and sum(map(len,roles))==len(set.union(*roles))
 assert [len(sets[k]) for k in sets]==[245,8,8,9]
 assert [sum(len(r['targets']) for r in sets[k]) for k in sets]==[1960,460,472,852]
 assert all(len(r['targets'])==8 for r in sets['train'])
 config=dict(seeds=[17,29],epochs=3,updates=735,supervised=5880,readout_epochs=3,optimizer='AdamW',lr=1e-4,weight_decay=.01,clip=1.,precision='FP32',frame_microbatch=1,augmentation='none',region_weight=.25,base_A=str(v2.A/'epoch03.pt'),base_sha=v2.core.digest(v2.A/'epoch03.pt'),V2_source=v2.core.digest(v2.OUT/'protocol.json'),expanded=v2.core.digest(ex.OUT/'manifest.json'),orders=p['orders'],sets=sets,protected_sources=p['protected_sources'],code={str(Path(f)):v2.core.digest(Path(f)) for f in [__file__,Path(__file__).with_name('learnable_forensic_encoder.py'),ROOT/'pvst_ainpaint_r0_matched_head_v1/head.py']})
 if (O/'protocol.json').exists():assert read(O/'protocol.json')==config
 else:save(O/'protocol.json',config)
 return config,p

def data(r):
 paths=dict(r['frames'])
 for i,m in v2.targets(r):yield i,paths[i],m

def train_encoder(s,cfg,smoke=False):
 seed(s);model=ForensicEncoder().cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
 folder=O/str(s)/('smoke_encoder' if smoke else 'encoder');folder.mkdir(parents=True,exist_ok=True)
 initial=folder/'initial.pt'
 if not initial.exists():atomic(initial,{k:q.detach().cpu() for k,q in model.state_dict().items()})
 resume=folder/'resume.pt';step=0;history=[]
 if resume.exists() and not smoke:
  q=torch.load(resume,weights_only=False,map_location='cpu');model.load_state_dict(q['model']);opt.load_state_dict(q['opt']);step=q['step'];history=q['history'];torch.set_rng_state(q['rng']);torch.cuda.set_rng_state_all(q['cuda_rng'])
 if step==735:return model.eval().requires_grad_(False)
 queue=[(ep,j) for ep,order in enumerate(cfg['orders']) for j in order]
 if smoke:queue=[queue[0],queue[0]]
 for n,(ep,j) in enumerate(queue):
  if n<step:continue
  r=cfg['sets']['train'][j];model.train();opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();start=time.monotonic();parts=[]
  for i,p,m in data(r):
   out=model(rgb(p));g=gt(m);lp=pixel(out['logits'],g);lr=region_loss(out['region_logits'],g);((lp+.25*lr)/8).backward();parts.append([float(lp.detach()),float(lr.detach())]);del out
  grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1));assert np.isfinite(grad)
  opt.step();torch.cuda.synchronize();rec=dict(epoch=ep+1,step=n+1,supervised=(n+1)*8,clip=r['clip'],pixel=float(np.mean(parts,0)[0]),region=float(np.mean(parts,0)[1]),gradient=grad,seconds=time.monotonic()-start,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved());history.append(rec);log('ENCODER',s,rec)
  # Fixed monitor consists of first target on four predeclared training clips.
  if smoke or (n+1)%245==0:
   monitor=[];model.eval()
   with torch.inference_mode():
    for q in cfg['sets']['train'][:4]:
     i,p,m=next(data(q));o=model(rgb(p));z=o['logits'][0].cpu().numpy();g=gt(m)[0].cpu().numpy();met,_=ex.score(z[None],g[None],0);monitor.append(dict(clip=q['clip'],frame=i,**met))
   save(folder/f'monitor_{n+1}.json',monitor)
  if not smoke:
   atomic(resume,dict(model=model.state_dict(),opt=opt.state_dict(),step=n+1,history=history,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
   if (n+1)%245==0:atomic(folder/f'epoch{ep+1:02}.pt',dict(model=model.state_dict(),step=n+1))
  write(folder/'curve.csv',history)
 return model.eval().requires_grad_(False)

@torch.inference_mode()
def base_cache(cfg,p,smoke=False):
 from unittest.mock import patch
 if smoke:cfg=dict(cfg,sets={'train':cfg['sets']['train'][:1]})
 model=v2.make(17,False).eval().requires_grad_(False)
 for split,rows in cfg['sets'].items():
  for j,r in enumerate(rows):
   dest=O/'base_A'/split/(r['clip']+'.npz');dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.exists():continue
   # BASE_A predictions are same-frame outputs from frozen historical A.
   original=(v2.OUT/'BASE_A'/f'{"evaluation" if split=="old" else "calibration"}_{j:03}.npz') if split in ['old','calibration'] else ex.OUT/'predictions/base/BASE_A'/f"{r['clip']}.npz"
   frames=np.array([i for i,_,_ in data(r)]);g=np.stack([v2.core.image(m,'L')>=128 for _,_,m in data(r)])
   if split!='train' and original.exists():
    with np.load(original) as f:assert np.array_equal(f['frame'],frames) and np.array_equal(f['gt'],g);z=f['z'].copy()
   else:
    pp=dict(p)
    sr=ex.OUT if split=='expanded' else v2.OUT;fr=ex.OUT if split=='expanded' else v2.v1.OUT
    if split=='expanded':pp['cache_routes']={f"{r['id']}/{i}":str(fr/'features'/r['id']/f'{i:05}.pt') for i,_ in r['frames']}
    original_detail=v2.old.detail
    def cpu_detail(*a):return tuple(t.cpu() for t in original_detail(*a))
    with patch.object(v2,'OUT',sr),patch.object(v2.v1,'OUT',fr),patch.object(v2.old,'detail',side_effect=cpu_detail),patch.object(v2.core,'atomic_torch',side_effect=RuntimeError('No frontend extraction')):
     inp,details,_=v2.prepare(model,pp,r)
    z=[]
    with v2.old.autocast():
     for detail,block in zip(details,inp[0]):z.append(v2.old.decode(model.base,model.base.pixel,tuple(t.cuda() for t in detail),block).cpu().numpy())
    z=np.stack(z)
   with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,z=z,gt=g,frame=frames)
   dest.with_suffix('.tmp').replace(dest);log('BASE CACHE',split,j+1,len(rows),r['clip'])
   if smoke:return

@torch.inference_mode()
def encoder_cache(model,s,cfg):
 for split,rows in cfg['sets'].items():
  for j,r in enumerate(rows):
   dest=O/str(s)/'frozen'/split/(r['clip']+'.npz');dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.exists():continue
   zs=[];rels=[];gs=[];frames=[]
   for i,p,m in data(r):
    out=model(rgb(p));zs.append(out['logits'][0].cpu().numpy());rels.append(out['F_rel'][0].float().cpu().numpy());gs.append(gt(m)[0].cpu().numpy());frames.append(i)
   with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,z=np.stack(zs),rel=np.stack(rels),gt=np.stack(gs),frame=frames)
   dest.with_suffix('.tmp').replace(dest);log('ENCODER CACHE',s,split,j+1,len(rows))

def train_readouts(s,cfg):
 for use in [False,True]:
  seed(s+1000);model=Readout(use).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);folder=O/str(s)/('A_FORENSIC' if use else 'A_ONLY');folder.mkdir(exist_ok=True)
  initial=O/str(s)/'readout_initial.pt'
  if initial.exists():
   ref=torch.load(initial,weights_only=True,map_location='cpu');assert all(torch.equal(q.cpu(),ref[k]) for k,q in model.state_dict().items())
  else:atomic(initial,{k:q.detach().cpu() for k,q in model.state_dict().items()})
  dest=folder/'resume.pt';step=0;history=[]
  if dest.exists():
   q=torch.load(dest,weights_only=False,map_location='cpu');model.load_state_dict(q['model']);opt.load_state_dict(q['opt']);step=q['step'];history=q['history'];torch.set_rng_state(q['rng']);torch.cuda.set_rng_state_all(q['cuda_rng'])
  for ep,order in enumerate(cfg['orders']):
   for j in order:
    n=ep*245+order.index(j)
    if n<step:continue
    r=cfg['sets']['train'][j];start=time.monotonic();opt.zero_grad(set_to_none=True);values=[]
    with np.load(O/'base_A/train'/f"{r['clip']}.npz") as a,np.load(O/str(s)/'frozen/train'/f"{r['clip']}.npz") as f:
     assert np.array_equal(a['frame'],f['frame']) and np.array_equal(a['gt'],f['gt'])
     for az,fz,rel,g in zip(a['z'],f['z'],f['rel'],f['gt']):
      z=model(torch.from_numpy(az)[None].cuda(),torch.from_numpy(fz)[None].cuda(),torch.from_numpy(rel)[None].cuda());loss=pixel(z,torch.from_numpy(g)[None].cuda());(loss/8).backward();values.append(float(loss.detach()))
    torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();rec=dict(epoch=ep+1,step=n+1,supervised=(n+1)*8,loss=float(np.mean(values)),seconds=time.monotonic()-start);history.append(rec);log('READOUT',s,use,rec)
    atomic(dest,dict(model=model.state_dict(),opt=opt.state_dict(),step=n+1,history=history,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()));write(folder/'curve.csv',history)
    if (n+1)%245==0:
     atomic(folder/f'epoch{ep+1:02}.pt',dict(model=model.state_dict(),step=n+1))
     monitor=[]
     with torch.inference_mode():
      for q in cfg['sets']['train'][:4]:
       with np.load(O/'base_A/train'/f"{q['clip']}.npz") as aa,np.load(O/str(s)/'frozen/train'/f"{q['clip']}.npz") as ff:
        z=model(torch.from_numpy(aa['z'][:1]).cuda(),torch.from_numpy(ff['z'][:1]).cuda(),torch.from_numpy(ff['rel'][:1]).cuda())[0].cpu().numpy()
        met,_=ex.score(z[None],aa['gt'][:1],0);monitor.append(dict(clip=q['clip'],frame=int(aa['frame'][0]),**met))
     save(folder/f'monitor_epoch{ep+1:02}.json',monitor)

@torch.inference_mode()
def predictions(s,cfg):
 models={}
 for arm,use in [('A_ONLY',False),('A_FORENSIC',True)]:
  q=torch.load(O/str(s)/arm/'epoch03.pt',weights_only=True,map_location='cpu');assert q['step']==735
  model=Readout(use).cuda().eval();model.load_state_dict(q['model']);models[arm]=model
 for split in ['calibration','old','expanded']:
  for j,r in enumerate(cfg['sets'][split]):
   for arm in ['BASE_A','FORENSIC','A_ONLY','A_FORENSIC']:
    dest=O/str(s)/'predictions'/arm/split/(r['clip']+'.npz');dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():continue
    with np.load(O/'base_A'/split/f"{r['clip']}.npz") as a,np.load(O/str(s)/'frozen'/split/f"{r['clip']}.npz") as f:
     assert np.array_equal(a['frame'],f['frame']) and np.array_equal(a['gt'],f['gt'])
     if arm in ['BASE_A','FORENSIC']:z=a['z'] if arm=='BASE_A' else f['z']
     else:z=np.stack([models[arm](torch.from_numpy(az)[None].cuda(),torch.from_numpy(fz)[None].cuda(),torch.from_numpy(rel)[None].cuda())[0].cpu().numpy() for az,fz,rel in zip(a['z'],f['z'],f['rel'])])
     with dest.with_suffix('.tmp').open('wb') as out:np.savez(out,z=z,frame=a['frame'],gt=a['gt'])
    dest.with_suffix('.tmp').replace(dest)
   log('PREDICT',s,split,j+1,len(cfg['sets'][split]))

def evaluate(cfg):
 allrows=[];curves={};counts=[];cuts=[]
 def packets(s,arm,split):
  for r in cfg['sets'][split]:
   with np.load(O/str(s)/'predictions'/arm/split/f"{r['clip']}.npz") as f:yield r,{k:f[k].copy() for k in f.files}
 for s in [17,29]:
  thresholds={}
  for arm in ['BASE_A','FORENSIC','A_ONLY','A_FORENSIC']:
   cut=ex.xy.metrics.calibrate(packets(s,arm,'calibration'));thresholds[arm]=cut['threshold'];cuts.append(dict(seed=s,arm=arm,**cut))
   for split in ['old','expanded']:
    for r,p in packets(s,arm,split):
     metrics,curve=ex.score(p['z'],p['gt'],cut['threshold']);key=(s,arm,split,r['clip']);curves[key]=curve
     allrows.append(dict(seed=s,arm=arm,scope=split,source=r['source'],clip=r['clip'],**metrics))
     log('EVAL',s,arm,split,r['clip'],metrics['AP'])
  for split in ['old','expanded']:
   for r in cfg['sets'][split]:
    with np.load(O/str(s)/'predictions/BASE_A'/split/f"{r['clip']}.npz") as a:
     g=a['gt'];base=a['z']>=thresholds['BASE_A']
     for arm in ['FORENSIC','A_ONLY','A_FORENSIC']:
      with np.load(O/str(s)/'predictions'/arm/split/f"{r['clip']}.npz") as f:
       assert np.array_equal(a['gt'],f['gt']) and np.array_equal(a['frame'],f['frame']);pred=f['z']>=thresholds[arm]
       counts.append(dict(seed=s,source=r['source'],scope=split,clip=r['clip'],arm=arm,GT=int(g.sum()),background=int((~g).sum()),recovered=int((g&~base&pred).sum()),lost=int((g&base&~pred).sum()),new_FP=int((~g&~base&pred).sum()),removed_FP=int((~g&base&~pred).sum())))
 # Source-equal curve matching includes all four systems at the shared available FPR.
 columns=['AP','IoU','Dice','recall','FPR','precision','area']
 def average(rows,keys,cols):
  groups=defaultdict(list)
  for r in rows:groups[tuple(r[k] for k in keys)].append(r)
  return [dict(zip(keys,k),**{c:float(np.nanmean([r[c] for r in rs])) for c in cols}) for k,rs in groups.items()]
 src=average(allrows,['seed','arm','scope','source'],columns)
 for scope in ['old','expanded','combined']:
  names=sorted({r['source'] for r in allrows if scope=='combined' or r['scope']==scope})
  source_curves={}
  for s in [17,29]:
   for arm in ['BASE_A','FORENSIC','A_ONLY','A_FORENSIC']:
    for name in names:
     source_curves[s,arm,name]=np.mean([curves[s,arm,r['scope'],r['clip']] for r in allrows if r['seed']==s and r['arm']==arm and r['source']==name],axis=0)
  mean={k:np.mean([source_curves[*k,n] for n in names],axis=0) for k in [(s,a) for s in [17,29] for a in ['BASE_A','FORENSIC','A_ONLY','A_FORENSIC']]}
  cap=min(v[0,-1] for v in mean.values())
  for s in [17,29]:
   for arm in ['BASE_A','FORENSIC','A_ONLY','A_FORENSIC']:
    idx=np.searchsorted(mean[s,arm][0],cap+1e-12,'right')-1
    for name in names:
     row=next(r for r in src if r['seed']==s and r['arm']==arm and r['source']==name)
     # Combined duplicates are stored as a separate record.
     if scope=='combined':row=dict(row,scope='combined');src.append(row)
     row['matched_FPR']=float(source_curves[s,arm,name][0,idx]);row['matched_recall']=float(source_curves[s,arm,name][1,idx])
 columns+=['matched_FPR','matched_recall'];write(O/'clip_metrics.csv',allrows);write(O/'seed_source.csv',src);write(O/'thresholds.csv',cuts);write(O/'pixel_transitions.csv',counts)
 sources=average(src,['arm','scope','source'],columns);write(O/'source.csv',sources);macro=average(sources,['arm','scope'],columns);write(O/'macro.csv',macro)
 diffs=[];paired=[]
 for scope in ['old','expanded','combined']:
  for left,right in [('A_FORENSIC','A_ONLY'),('A_FORENSIC','BASE_A')]:
   a={r['source']:r for r in sources if r['scope']==scope and r['arm']==left};b={r['source']:r for r in sources if r['scope']==scope and r['arm']==right}
   for col in columns:
    names=sorted(a);x=np.array([a[k][col]-b[k][col] for k in names]);ci=np.percentile(np.random.default_rng(20261217).choice(x,(10000,len(x))).mean(1),[2.5,97.5]);worst=int(np.argmax(x));paired.append(dict(scope=scope,contrast=left+'-'+right,metric=col,mean=x.mean(),lo=ci[0],hi=ci[1],up=int(sum(x>0)),tie=int(sum(x==0)),down=int(sum(x<0)),largest_source=names[worst],without_largest=float(np.delete(x,worst).mean())))
    diffs.extend(dict(scope=scope,contrast=left+'-'+right,metric=col,source=k,difference=a[k][col]-b[k][col]) for k in names)
 write(O/'paired.csv',paired);write(O/'source_differences.csv',diffs)
 text=['# 学习式取证编码器一期结果','本轮核心问题是残差表示能否补充强同帧BASE_A的局部编辑判断。','实际流程为RGB约束残差、多尺度卷积与局部窗口、通道注意统计、独立定位；冻结后仅用训练来源拟合配对轻量读出。主差值为A_FORENSIC−A_ONLY。','检测能力、处理方式可读性与生成机制解释分别属于不同问题，本轮只评价编辑定位与互补性。','|范围|系统|AP|IoU|Dice|固定FPR|固定召回|精确率|匹配FPR|匹配召回|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in macro:text.append('|{scope}|{arm}|{AP:.5f}|{IoU:.5f}|{Dice:.5f}|{FPR:.3%}|{recall:.3%}|{precision:.3%}|{matched_FPR:.4%}|{matched_recall:.3%}|'.format(**r))
 text+=['## 主差值','|范围|比较|AP差值|来源95%区间|升平降|去最大贡献来源|','|---|---|---:|---|---|---:|']
 for r in paired:
  if r['metric']=='AP':text.append('|{scope}|{contrast}|{mean:+.6f}|[{lo:+.6f},{hi:+.6f}]|{up}/{tie}/{down}|{largest_source}: {without_largest:+.6f}|'.format(**r))
 text+=['阈值仅取460定阈帧，Pixel AP按正GT帧、视频、来源等权；种子先在来源内平均。相近FPR由GT扫描曲线产生，只是排序诊断。各模型各自定阈，像素转移包含操作点变化。','历史A骨干及同帧头已适配，这个固定起点与从头编码器训练预算不同。A_ONLY和A_FORENSIC同初值及更新，但屏蔽组有效容量较小。开发集已多轮研究使用，保护测试未使用。','训练观察见各阶段curve.csv和monitor文件。冻结训练表示易拟合，须与新来源开发结果共同解释，不能以欠拟合或小收益否定路线。','固定样例及参数资源见preparation_report.md，原始浮点预测、格描述、GT和帧键已保存。']
 preview=[]
 from scipy.special import expit
 for split in ['old','expanded']:
  r=cfg['sets'][split][0];i,p,m=next(data(r));image=ex.core.image(p,'RGB');panels=[image,np.repeat((ex.core.image(m,'L')>=128)[...,None],3,2).astype('uint8')*255]
  for arm in ['BASE_A','FORENSIC','A_FORENSIC']:
   with np.load(O/'17/predictions'/arm/split/f"{r['clip']}.npz") as f:
    assert f['frame'][0]==i;panels.append(np.repeat((expit(f['z'][0])*255).astype('uint8')[...,None],3,2))
  name=r['clip']+'.png';Image.fromarray(np.hstack(panels)).save(O/name);preview.append(f'<p>{r["clip"]} frame {i}</p><img width="1200" src="{name}">')
 (O/'preview.html').write_text('<meta charset="utf-8"><p>RGB、GT、BASE_A、独立取证、融合；固定样例</p>'+''.join(preview))
 (O/'report.md').write_text('\n'.join(text));save(O/'complete.json',dict(status='COMPLETE'))

def smoke(cfg,p):
 from .learnable_forensic_encoder import ConstrainedResidual,StatisticalPool,region_map
 seed(17);torch.cuda.reset_peak_memory_stats();begin=time.monotonic();m=ForensicEncoder().cuda();r=cfg['sets']['train'][cfg['orders'][0][0]];i,path,mask=next(data(r));image=rgb(path);g=gt(mask)
 constant=max(float(a(torch.ones_like(image)).abs().max().detach()) for a in m.residual);assert constant<1e-5
 out=m(image);assert out['logits'].shape==(1,240,432) and out['F_rel'].shape==(1,558,256)
 assert int(out['valid'].sum())==103680
 torch.testing.assert_close(out['weights'].sum(2),torch.ones_like(out['weights'].sum(2)),atol=1e-5,rtol=1e-5)
 region_loss(out['region_logits'],g).backward(retain_graph=True);grads={k:float(q.grad.norm()) for k,q in m.named_parameters() if q.grad is not None}
 assert all(np.isfinite(list(grads.values()))) and grads['pool.score.weight']>0 and grads['residual.0.weight']>0
 m.zero_grad(set_to_none=True);pixel(out['logits'],g).backward()
 pixelgrad=float(m.pixel[-1].weight.grad.norm());assert pixelgrad>0 and np.isfinite(pixelgrad)

 a=out['logits'].detach();f=a*.5;rel=out['F_rel'].detach()
 seed(1017);aonly=Readout(False).cuda();seed(1017);both=Readout(True).cuda();assert all(torch.equal(q,both.state_dict()[k]) for k,q in aonly.state_dict().items())
 torch.testing.assert_close(aonly(a,f,rel),a,rtol=0,atol=0);torch.testing.assert_close(both(a,f,rel),a,rtol=0,atol=0)
 # Readout save/restore and actual frozen-input update, only discarded states.
 opt=torch.optim.AdamW(both.parameters(),lr=1e-4,weight_decay=.01)
 for _ in range(2):
  opt.zero_grad(set_to_none=True);pixel(both(a,f,rel),g).backward();opt.step()
 path=O/'smoke_readout.pt';atomic(path,dict(model=both.state_dict(),opt=opt.state_dict()))
 restored=Readout(True).cuda();restored_opt=torch.optim.AdamW(restored.parameters(),lr=1e-4,weight_decay=.01)
 q=torch.load(path,weights_only=True,map_location='cpu');restored.load_state_dict(q['model']);restored_opt.load_state_dict(q['opt'])
 torch.testing.assert_close(restored(a,f,rel),both(a,f,rel),rtol=0,atol=0)
 for net,op in [(both,opt),(restored,restored_opt)]:
  op.zero_grad(set_to_none=True);pixel(net(a,f,rel),g).backward();op.step()
 assert all(torch.equal(q,restored.state_dict()[k]) for k,q in both.state_dict().items())
 params=sum(q.numel() for q in m.parameters());readparams=sum(q.numel() for q in both.parameters());del m,out,aonly,both
 base_cache(cfg,p,smoke=True)
 model=train_encoder(17,cfg,smoke=True)
 save(O/'smoke.json',dict(status='PASSED',source=r['source'],clip=r['clip'],frame=i,constant_response=constant,encoder_params=params,readout_params=readparams,regional_gradients=grads,pixel_head_gradient=pixelgrad,save_restore_exact=True,seconds=time.monotonic()-begin,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),formal_started=False))
 log('SMOKE PASSED',time.monotonic()-begin)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args();torch.set_num_threads(4)
 cfg,p=plan()
 if args.smoke:smoke(cfg,p);return
 if (O/'complete.json').exists():log('COMPLETE; no rerun');return
 base_cache(cfg,p)
 for s in [17,29]:
  model=train_encoder(s,cfg);encoder_cache(model,s,cfg);del model;torch.cuda.empty_cache();train_readouts(s,cfg);predictions(s,cfg)
 evaluate(cfg)
if __name__=='__main__':main()
