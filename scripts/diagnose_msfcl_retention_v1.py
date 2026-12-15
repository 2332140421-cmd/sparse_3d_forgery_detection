"""Frozen MSFCL retention diagnostic. No detector optimization."""
import json, random, time, tarfile, subprocess, hashlib, sys, resource
from pathlib import Path
from collections import defaultdict
import cv2, numpy as np
from PIL import Image
from diagnose_msfcl_group_support_v1 import ROOT,V,EX,save,write,digest,metric,load_model
O=ROOT/'pvst_msfcl_forensic_information_retention_v1'
DATA=ROOT.parent/'secondary_datasets/ainpaint_spatial_v1'
PRE=ROOT/'pvst_diffueraser_forensic_compatibility_v1'
SEED=20261216
START=time.monotonic()
def read(p):return json.loads(p.read_text())
def freeze(p,x):
 if p.exists():assert read(p)==x,p
 else:save(p,x)
def log(*args):print(round(time.monotonic()-START,2),*args,flush=True)
def rgb(p):
 with Image.open(p) as im:
  assert im.size==(432,240)
  return np.array(im.convert('RGB'))
def mask(p):
 with Image.open(p) as im:
  assert im.size==(432,240)
  return np.array(im.convert('L'))>=128
def videos(path):
 cap=cv2.VideoCapture(str(path))
 try:
  while True:
   ok,b=cap.read()
   if not ok:break
   yield cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
 finally:cap.release()
def plan():
 O.mkdir(exist_ok=True)
 p=read(V/'protocol.json');m=read(EX/'manifest.json');t=p['sets']['train']
 groups=[set(r['source'] for r in rows) for rows in [t,p['sets']['calibration'],m['old'],m['expanded']]]+[set(p['protected_sources'])]
 assert list(map(len,groups[:4]))==[237,8,8,8] and sum(map(len,groups))==len(set.union(*groups))
 assert sum(len(r['targets']) for r in p['sets']['calibration'])==460
 chosen=sorted(random.Random(SEED).sample(sorted(groups[0]),64))
 rows=[min((r for r in t if r['source']==s),key=lambda r:r['clip']) for s in chosen]+m['old']+m['expanded']
 rev=read(DATA/'dataset_version.json')['sha']
 assert rev=='3dfae9aca06b058aef7996349a2df83d2ec5b717'
 files={}
 for kind,tar in [('real',DATA/'input_frames.tar'),('edit',ROOT/'pvst_ainpaint_unseen_method_eval_v1/DiffuEraser.tar')]:
  log('index',tar)
  with tarfile.open(tar,'r:') as arc:
   wanted={f"{tar.stem}/432x240_recompressed_{codec}/{r['clip']}.mp4":(r['clip'],codec) for r in rows for codec in ['h264','hevc']}
   for h in arc:
    if h.name not in wanted:continue
    clip,c=wanted[h.name];dest=O/'media'/kind/c/(clip+'.mp4');dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists() or dest.stat().st_size!=h.size:dest.write_bytes(arc.extractfile(h).read())
    assert dest.stat().st_size==h.size
    files[kind,clip,c]=dest
 records=[];audit=[]
 for j,r in enumerate(rows):
  clip=r['clip'];frames=dict(r['frames']);real={int(x.stem):str(x) for x in (DATA/'frames/input_frames/432x240'/clip).glob('*.png')}
  assert set(frames)<=real.keys()
  if j<64:
   masks={int(x.stem):str(x) for x in (DATA/'frames/input_masks/resized_432x240'/clip).glob('*.png')}
   ids=sorted(frames.keys()&masks.keys());ids=[ids[k] for k in np.linspace(0,len(ids)-1,min(8,len(ids))).round().astype(int)]
  else:
   masks={int(i):x for i,x in r['targets'].items()};ids=sorted(masks)
  assert ids and set(ids)<=frames.keys()
  for i in ids:mask(masks[i])
  for kind,paths in [('real',real),('edit',frames)]:
   ctx=sorted(paths);assert len(ctx)==len(set(ctx))
   base={i:rgb(paths[i]) for i in ctx}
   variants={'base':None}
   for c in ['h264','hevc']:
    f=files.get((kind,clip,c));info=dict(kind=kind,clip=clip,codec=c,context=len(ctx),reason='missing')
    audit.append(info)
    if not f:continue
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,avg_frame_rate:frame=best_effort_timestamp_time','-of','json',f]))
    s=meta['streams'][0];ts=np.array([float(x['best_effort_timestamp_time']) for x in meta['frames']])
    info.update(s,count=len(ts),sha=digest(f))
    if s['codec_name']!=c or (s['width'],s['height'])!=(432,240) or len(ts)<=max(ctx) or not np.all(np.diff(ts)>0) or np.ptp(np.diff(ts))>.001:
     info['reason']='codec/size/count/time';continue
    errors=[];count=0
    for i,im in enumerate(videos(f)):
     count+=1
     if i in base:errors.append(float(cv2.absdiff(base[i],im).mean()))
    info.update(decoded=count,max_mae=max(errors,default=None),pts0=ts[0],dt=float(np.median(np.diff(ts))))
    if count!=len(ts) or len(errors)!=len(ctx) or max(errors)>15:
     info['reason']='decode/content';continue
    info['reason']='ok';variants[c]=str(f)
   records.append(dict(clip=clip,source=r['source'],split='train' if j<64 else 'dev',kind=kind,paths={str(i):paths[i] for i in ctx},ids=ids,masks={str(i):masks[i] for i in ids},versions=variants,expanded=j>=64+len(m['old'])))
  log('align',j+1,clip,len(ids),[(x['reason'],x.get('max_mae')) for x in audit[-4:]])
 assert sum(len(r['ids']) for r in records if r['split']=='dev' and r['kind']=='edit')==1324
 write(O/'alignment.csv',audit)
 freeze(O/'manifest.json',dict(revision=rev,seed=SEED,records=records))

FULL=np.arange(558).reshape(18,31)[:17,:30].flatten()
def tiles(x):
 return x[:238,:420].reshape(17,14,30,14).transpose(0,2,1,3).reshape(510,14,14)
def stats(x):
 def corr(a,b):
  a=a.reshape(len(a),-1);b=b.reshape(len(b),-1)
  a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
  d=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
  return np.divide((a*b).sum(1),d,out=np.zeros_like(d),where=d>0)
 x=x.astype(float);avg=lambda y:y.mean((1,2))
 power=abs(np.fft.fft2(x-avg(x)[:,None,None]))**2/196**2
 f=np.fft.fftfreq(14);radius=np.hypot(f[:,None],f)/np.sqrt(.5)
 bands=[power[:,(radius>lo)&(radius<=hi)].sum(1) for lo,hi in [(0,1/3),(1/3,2/3),(2/3,1.000001)]]
 return np.column_stack([avg(x),x.std((1,2)),avg(abs(x)),np.sqrt(avg(x*x)),corr(x[:,:,:-1],x[:,:,1:]),corr(x[:,:-1],x[:,1:]),*bands]).astype('f')
def preview(img,gt,n,mean,stat,path):
 def heat(a):
  lo,hi=np.percentile(a,[2,98]);v=np.clip((a-lo)/max(hi-lo,1e-12)*255,0,255).astype('uint8')
  return cv2.applyColorMap(v,cv2.COLORMAP_VIRIDIS)[:,:,::-1]
 grid=lambda a:np.repeat(np.repeat(a.reshape(18,31),14,0),14,1)[:240,:432]
 p=np.zeros((240,432,3),np.uint8);p[:238,:420]=heat(grid(np.bincount(FULL,weights=stat[:,1],minlength=558))[:238,:420])
 Image.fromarray(np.hstack([img,np.repeat(gt[:,:,None],3,2).astype('uint8')*255,heat(n),heat(grid(mean)),p])).save(path)
def packet(r,v):
 return O/'features'/r['kind']/v/(r['clip']+'.npz')
def extract(rows):
 import torch
 from torch.nn import functional as F
 from research_tools.xyz_pilot import expanded_v2 as ex, xy_depth_run as xy
 v2=ex.v2;core=v2.core
 cfg=read(V/'config.json')
 assert all(digest(Path(k))==h for k,h in cfg['code'].items())
 assert digest(v2.A/'epoch03.pt')==cfg['base_sha256']
 models={i:load_model(i) for i in [17,29]}
 assert all(not m.training and not any(x.requires_grad for x in m.parameters()) for m in models.values())
 ident=read(xy.CORE/'identity.json');cp=Path(read(xy.CORE/'R0.json')['checkpoint'])
 assert core.digest(cp)==ident['checkpoint_sha256'] and core.digest(core.WEIGHT)==ident['backbone_sha256']
 freeze(O/'config.json',dict(manifest=digest(O/'manifest.json'),models={str(i):digest(ex.weight(str(i),'COMPAT_C_V2')) for i in models},official=cfg,dino=ident,noise=ex.v1.WEIGHT,seed=SEED,full_cells=FULL.tolist(),bands=[1/3,2/3,1],C=1,max_iter=500,train_cells_per_frame=64,weight='balanced',bootstrap=10000))
 torch.use_deterministic_algorithms(True)
 dino=noise=None;base=models[17].base
 pos=((models[17].anchors//31)*14+7)*432+(models[17].anchors%31)*14+7
 with torch.inference_mode():
  import csv
  media_sha={(a['kind'],a['clip'],a['codec']):a['sha'] for a in csv.DictReader((O/'alignment.csv').open()) if a['reason']=='ok'}
  for j,r in enumerate(rows):
   for v,file in r['versions'].items():
    dest=packet(r,v)
    if dest.exists() and dest.with_suffix('.json').exists():
     assert dest.stat().st_size==read(dest.with_suffix('.json'))['bytes']
     continue
    if file:assert digest(Path(file))==media_sha[r['kind'],r['clip'],v]
    log('extract',j+1,len(rows),v,r['kind'],r['clip'])
    tic=time.monotonic();torch.cuda.reset_peak_memory_stats()
    ids=list(map(int,r['paths']));pick=[ids.index(i) for i in r['ids']]
    group=('authentic' if r['kind']=='real' else 'DiffuEraser')+'/'+r['clip']
    fields=defaultdict(list);bs=[];ns=[];refs=[];fresh=0;err=0.;reuse=0
    stream=((i,im) for i,im in enumerate(videos(file)) if str(i) in r['paths']) if file else ((i,None) for i in ids)
    for k,(i,im) in enumerate(stream):
     assert i==ids[k]
     orig=r['paths'][str(i)]
     cache=(EX if r['expanded'] and r['kind']=='edit' else PRE)/'features'/group/f'{i:05}.pt'
     state=(EX if r['expanded'] else V)/'a_states_deterministic'/group/f'{i:05}.pt'
     if not file and cache.exists():
      q=torch.load(cache,map_location='cpu',weights_only=True)
      assert q['frame']==i and Path(q['rgb']).resolve()==Path(orig).resolve(),(q['rgb'],orig)
      a,n=q['a'],q['n']
     else:
      if im is None:im=rgb(orig)
      image=torch.from_numpy(im).cuda()
      if noise is None:noise=ex.v1.extractor('cuda')
      n=noise(image.permute(2,0,1)[None].float()/255)[0].cpu()
      route=xy.CORE/'cache'/('real' if r['kind']=='real' else 'DiffuEraser')/r['clip']/f'{i:05}.pt'
      if not file and route.exists():
       q=torch.load(route,map_location='cpu',weights_only=True,mmap=True);assert q['frame_index']==i
       a=q['patch']
      else:
       if dino is None:
        net=core.build();core.load_adaptation(net,torch.load(cp,weights_only=True,map_location='cpu')['adaptation_state'])
        dino=net.backbone.requires_grad_(False).eval().cuda()
       padded=ex.normalize_pad(image)
       with v2.old.autocast():a=ex.token_grid(dino.forward_features(padded),padded.shape[-2:])[0].cpu()
       fresh+=1
     assert a.shape==(1024,18,31) and n.shape==(1,240,432)
     avg=lambda x:F.avg_pool2d(F.pad(x[None].float(),(0,2,0,12)),14)
     mu=(avg(n)/avg(torch.ones_like(n))).reshape(558,1)
     ns.append(mu)
     if not file and state.exists():
      q=torch.load(state,map_location='cpu',weights_only=True);assert q['frame']==i
      block,ref=q['blocks'],q['reference'];reuse+=1
     else:
      if im is None:im=rgb(orig)
      f=dict(xy.ROUTE,frame_index=i,patch_grid=a,point_rgb=torch.from_numpy(im.reshape(-1,3)),point_coordinates=torch.cat((xy.UV,torch.zeros(103680,1)),1),supervised=True)
      with v2.old.autocast():
       u,raw,proj,grid,_=v2.old.detail(base,f);c=f['centers'].cuda()
       block=base.spatial(base.pool(f,torch.cat((c,c[:,:1]*0),1)),c,f['neighbors'].cuda()).cpu()
       ref=base.local.expand_detail(raw,grid[pos],u[pos],proj[pos]).float().cpu()
     bs.append(block);refs.append(ref)
     if k in pick:
      x=n[0].float().numpy();b=tiles(x);st=stats(b)
      realmean=np.array([x[y:y+14,l:l+14].mean(dtype=float) for y in range(0,240,14) for l in range(0,432,14)])
      err=max(err,float(np.abs(realmean-mu.numpy().ravel()).max()))
      assert np.allclose(realmean,mu.numpy().ravel(),atol=2e-6,rtol=1e-5)
      gt=mask(r['masks'][str(i)]) if r['kind']=='edit' else np.zeros((240,432),bool)
      for name,val in dict(F1=a.float().reshape(1024,-1).T.numpy()[FULL],F2=b.reshape(510,196),F3=mu.numpy()[FULL],Fstat=st,count=tiles(gt).sum((1,2))).items():fields[name].append(val)
      if not file and r['kind']=='edit' and i==r['ids'][len(pick)//2] and j<5:
       preview(rgb(orig),gt,x,mu.numpy(),st,O/(r['clip']+'.png'))
     if k%30==0:log(v,k+1,len(ids))
    assert len(bs)==len(ids)
    out={k:np.stack(x) for k,x in fields.items()}
    B,N,H=[torch.stack(x).cuda() for x in [bs,ns,refs]]
    sel=torch.tensor(pick,device='cuda');idx=torch.tensor(ids,device='cuda')
    timings={}
    for seed,m in models.items():
     t=time.monotonic()
     def hook(key):
      def take(module,args,y):
       x=B+y if key=='F5' else y[0].reshape_as(B)
       out[key+'_'+str(seed)]=x[sel][:,FULL.tolist()].float().cpu().numpy()
      return take
     handles=[layer.register_forward_hook(hook(key)) for key,layer in zip(['F5','F6','F7'],[m.forensic,m.rounds[0],m.rounds[3]])]
     with v2.old.autocast():m.features(B,N,idx,H,sel)
     for h in handles:h.remove()
     projected=m.forensic(N)
     torch.testing.assert_close(projected,N*m.forensic.weight[:,0],atol=1e-6,rtol=1e-5)
     timings[seed]=time.monotonic()-t
    assert all(np.isfinite(x).all() for x in out.values())
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,**out,ids=r['ids'],context=ids)
    dest.with_suffix('.tmp').replace(dest)
    info=dict(seconds=time.monotonic()-tic,round_seconds=timings,context=len(ids),targets=len(pick),new_dino=fresh,blocks_reused=reuse,mean_error=err,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),bytes=dest.stat().st_size)
    save(dest.with_suffix('.json'),info);log(info)

STAGES=['F1','F2','F3','Fstat']+[f'F{k}_{s}' for k in [5,6,7] for s in [17,29]]
TASKS={'A1':('base','h264'),'A2':('base','hevc'),'A3':('h264','hevc'),'B':('base',)}
def data(r,v,key):
 with np.load(packet(r,v)) as f:
  assert np.array_equal(f['ids'],r['ids'])
  if key.startswith('P') or key=='shuffle':
   extra=f[dict(P1='F3',P2='Fstat',P3='F2',shuffle='Fstat')[key]]
   if key=='shuffle':
    extra=np.random.default_rng(SEED).permutation(extra.reshape(-1,9)).reshape(extra.shape)
   x=np.concatenate([f['F1'],extra],-1)
  else:x=f[key]
  return x,f['count']
def sampling(r,c,real):
 rng=np.random.default_rng(SEED+int(hashlib.sha256(r['clip'].encode()).hexdigest()[:8],16))
 for i,y in enumerate(c):
  if real:yield rng.choice(510,64,replace=False)+510*i
  else:
   pos=np.flatnonzero(y==196);neg=np.flatnonzero(y==0)
   yield np.r_[rng.permutation(pos)[:32],rng.permutation(neg)[:64-min(32,len(pos))]]+510*i
def train(rows,task,key):
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
 xs=[];ys=[]
 for r in rows:
  if r['split']!='train':continue
  for j,v in enumerate(TASKS[task]):
   x,c=data(r,v,key);idx=np.concatenate(list(sampling(r,c,task!='B')))
   xs.append(x.reshape(len(c)*510,-1)[idx])
   ys.append((c.ravel()[idx]==196).astype(int) if task=='B' else np.full(len(idx),j))
 X=np.concatenate(xs);y=np.concatenate(ys)
 sc=StandardScaler().fit(X)
 model=LogisticRegression(C=1,max_iter=500,class_weight='balanced',solver='lbfgs').fit(sc.transform(X),y)
 w=model.coef_[0]/sc.scale_;b=model.intercept_[0]-w@sc.mean_
 return w,b,dict(d=len(w),n=len(y),positive=int(y.sum()),iterations=int(model.n_iter_[0]),converged=bool(model.n_iter_[0]<500))
def quant(x):
 return dict(zip(['p10','median','p90'],np.percentile(x,[10,50,90]).tolist()))
def distance(x,y):
 return np.linalg.norm(x-y,axis=-1)/np.maximum(np.linalg.norm(x,axis=-1)+np.linalg.norm(y,axis=-1),1e-12)
def probe(rows,task,key):
 from sklearn.metrics import balanced_accuracy_score
 tic=time.monotonic();real=task!='B'
 rows=[r for r in rows if r['kind']==('real' if real else 'edit') and set(TASKS[task])<=r['versions'].keys()]
 w,b,fit=train(rows,task,key)
 scores=defaultdict(list);dists=[];res=[];strata=[]
 for r in rows:
  vs=TASKS[task] if real else list(r['versions']) if r['split']=='dev' else ['base']
  for j,v in enumerate(vs):
   x,c=data(r,v,key)
   pred=x.reshape(-1,len(w))@w+b
   if real:
    if j==0:first=x
    else:
     for typ,vals in [('paired',distance(first,x)),('within_left',distance(first,np.roll(first,255,1))),('within_right',distance(x,np.roll(x,255,1)))]:
      dists.append(dict(task=task,key=key,split=r['split'],clip=r['clip'],source=r['source'],comparison=typ,**quant(vals)))
   else:
    if not j:original=c
    else:assert np.array_equal(c,original)
   scores[r['split'],r['source'],task if real else v].append((np.full(c.size,j) if real else c.ravel(),pred))
 for (split,src,v),pairs in scores.items():
  c,z=[np.concatenate(p) for p in zip(*pairs)]
  row=dict(task=task,key=key,split=split,source=src,version=v,reason='no pure edit' if not real and not np.any(c==196) else '')
  if real:
   res.append(dict(row,BA=balanced_accuracy_score(c,z>=0),**metric(c,z)))
  else:
   for label,sel in zip(['U','low','mid','high','E'],[c==0,(c>0)&(c<=49),(c>49)&(c<147),(c>=147)&(c<196),c==196]):
    strata.append(dict(row,stratum=label,n=int(sel.sum()),**(quant(z[sel]) if sel.any() else {})))
   keep=(c==0)|(c==196)
   res.append(dict(row,**metric((c[keep]==196).astype(int),z[keep])))
 fit.update(task=task,key=key,seconds=time.monotonic()-tic,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return dict(metrics=res,fit=fit,strata=strata,distances=dists,w=w.tolist(),b=b)

def aggregate(parts,dest):
 from types import SimpleNamespace
 dest.mkdir(exist_ok=True,parents=True)
 for name in ['metrics','strata','distances','fit']:
  rows=[r for p in parts for r in ([p[name]] if name=='fit' else p[name])]
  write(dest/(name+'.csv'),rows)
 d=[dict(r,stage=r['key'].split('_')[0]) for p in parts for r in p['metrics']]
 cols=['AP','AUROC','BA','fpr_005','recall_005','fpr_01','recall_01']
 keys=['task','split','version']
 def grouped(t,fields):
  g=defaultdict(list)
  for r in t:g[tuple(r[k] for k in fields)].append(r)
  return g
 def summarize(t,fields):
  for ids,g in sorted(grouped(t,fields).items()):
   a=dict(zip(fields,ids));a.update(sources=len(g),valid_sources=sum(np.isfinite(r['AP']) for r in g))
   for col in cols:
    vals=[r[col] for r in g if col in r and np.isfinite(r[col])]
    a[col]=float(np.mean(vals)) if vals else float('nan')
   yield a
 write(dest/'seed_macro.csv',list(summarize(d,keys+['key'])))
 source=list(summarize(d,keys+['stage','source']))
 write(dest/'source_mean.csv',source)
 macro=list(summarize(source,keys+['stage']));write(dest/'macro.csv',macro)
 delta=[];pairs=[]
 for (task,split,v),g in grouped(source,keys).items():
  by={k:{r['source']:r for r in rs} for (k,),rs in grouped(g,['stage']).items()}
  for a,b in [('P1','F1'),('P2','P1'),('P2','F1'),('P3','F1'),('P2','shuffle'),('F5','F1'),('F6','F5'),('F7','F6'),('Fstat','F3'),('F2','F3')]:
   if a not in by or b not in by:continue
   for col in cols:
    diffs={i:r[col]-by[b][i][col] for i,r in by[a].items() if np.isfinite(r[col]+by[b][i][col])}
    if not diffs:continue
    desc=dict(task=task,split=split,version=v,contrast=a+'-'+b,metric=col)
    pairs.extend(dict(desc,source=i,diff=h) for i,h in diffs.items())
    x=np.array(list(diffs.values()))
    ci=np.percentile(np.random.default_rng(SEED).choice(x,(10000,len(x))).mean(1),[2.5,97.5])
    delta.append(dict(desc,mean=x.mean(),lo=ci[0],hi=ci[1],up=(x>0).sum(),tie=(x==0).sum(),down=(x<0).sum()))
 write(dest/'paired.csv',delta);write(dest/'source_delta.csv',pairs)
 return [SimpleNamespace(**r) for r in macro],delta

def report(rows,parts,macro,delta,dest):
 info=[read(packet(r,v).with_suffix('.json')) for r in rows for v in r['versions']]
 out=['# MSFCL 取证信息保留能力诊断 V1','**核心工作**　以真实片处理版本和编辑区域标签分别检验冻结表示的线性可读性。','**实际数据流**　原生图块、残差与格统计，以及冻结 VIDEO_MSFCL 融合输入和第1、4轮状态，按来源隔离拟合线性探针。','**与此前区别**　直接比较残差保留形式给 DINO 带来的增量。此前的编辑归属代理和漏检群体支持不回答这一问题。','**验证边界**　仅检验表示可读性。训练来源已供正式模型适配，开发集经多轮研究使用。不能证明正式网络使用了该信息，或改善了像素定位。','详见仓库 docs/pvst/msfcl_retention_v1.md 和 config.json。P0 即 F1。无正类来源见 metrics.csv 的 P=0，排除于排序宏平均。','## 来源等权结果','|任务/版本|特征|训练 AP|开发 AP|开发 AUROC|BA|实际 FPR / 召回 0.5%|实际 FPR / 召回 1%|有效来源|','|---|---|---:|---:|---:|---:|---|---|---:|']
 for r in (q for q in macro if q.split=='dev'):
  train=next(q for q in macro if q.task==r.task and q.stage==r.stage and q.split=='train')
  out.append(f'|{r.task}/{r.version}|{r.stage}|{train.AP:.5f}|{r.AP:.5f}|{r.AUROC:.5f}|{r.BA:.4f}|{r.fpr_005:.4%}/{r.recall_005:.3%}|{r.fpr_01:.4%}/{r.recall_01:.3%}|{r.valid_sources}/{r.sources}|'.replace('nan','—'))
 out+=['## C · 基础版来源配对差值','|比较|指标|均值|95%区间|升/平/降|','|---|---|---:|---|---|']
 for d in delta:
  if d['split']=='dev' and d['version']=='base' and d['metric'] in ['AP','recall_005']:
   out.append('|{contrast}|{metric}|{mean:+.5f}|[{lo:+.5f},{hi:+.5f}]|{up}/{tie}/{down}|'.format(**d))
 def values(k,col='AUROC'):
  return '、'.join(f'{r.task} {getattr(r,col):.5f}' for r in macro if r.split=='dev' and r.stage==k and r.version not in ('h264','hevc'))
 def effect(k):
  d=next(x for x in delta if x['contrast']==k and x['version']=='base' and x['metric']=='AP' and x['split']=='dev')
  return f"{d['mean']:+.5f}（"+('区间全正' if d['lo']>0 else '区间全负' if d['hi']<0 else '区间含零')+'）'
 out+=['## 八项判断','A1 基础/H.264，A2 基础/HEVC，A3 H.264/HEVC。前三项按 AUROC 与 0.5 比较，B 为编辑判别。',
 '1. DINO 的处理与编辑读取结果为 '+values('F1'),'2. 原始残差线性读取为 '+values('F2')+'。低线性成绩不能排除非线性信息。',
 '3. 单均值为 '+values('F3')+'。九统计为 '+values('Fstat'),'4. 编辑 Region AP 分别为 '+ '；'.join(k+' '+values(k,'AP').split('、')[-1] for k in ['F2','F3','Fstat'])+'。以逐来源正类比例为随机参考。',
 '5. DINO 加均值的 AP 增量为 '+effect('P1-F1'),'6. 统计相对均值 '+effect('P2-P1')+'，相对 DINO '+effect('P2-F1')+'，相对打乱 '+effect('P2-shuffle')+'。原布局相对 DINO '+effect('P3-F1'),
 '7. 融合及更新后 AUROC 为 '+'；'.join(k+' '+values(k) for k in ['F5','F6','F7'])+'。F1→F5 同时经过视觉块编码。',
 '8. '+('支持优先验证保留残差统计，仍需正式定位对照。' if all('全正' in effect(k) for k in ['P2-F1','P2-P1','P2-shuffle']) else '尚不足以仅凭统计探针优先替换取证编码器。结合 P3 及低误报结果判断，处理识别单独提升不支持改造。'),
 '## 执行记录',f"累计取数 {sum(i['seconds'] for i in info):.1f} 秒，新增 DINO {sum(i['new_dino'] for i in info)} 帧，复用 A {sum(i['blocks_reused'] for i in info)} 帧。峰值 allocated/reserved {max(i['allocated'] for i in info)/2**30:.2f}/{max(i['reserved'] for i in info)/2**30:.2f} GiB。探针 {len(parts)} 个，未达到收敛判据 {sum(not p['fit']['converged'] for p in parts)} 个，详见 fit.csv。",'同位置与同版异格归一化距离见 distances.csv，混合格响应见 strata.csv。两种子单列 seed_macro.csv，再于来源内等权合并。所有 FPR 是区域级排序诊断。']
 out+=['','基础开发集使用16来源1324帧。压缩编辑版排除 drift_1 的22帧，余15来源1302帧，未重新拟合。真实版本三组均保留16来源。每帧按正式558格计算，探针公共位置为510个完整格。','累计探针耗时 %.1f 秒，进程峰值 RSS %.2f GiB。'%(sum(p['fit']['seconds'] for p in parts),max(p['fit']['rss_kib'] for p in parts)/1048576),'训练片预览从左到右为 RGB、GT、原始残差、格均值、格标准差。','![bear](bear.png)','![moto](moto_10.png)']
 (dest/'report.md').write_text('\n\n'.join(out[:6])+'\n\n'+'\n'.join(out[6:])+'\n')

def coverage():
 rows=read(O/'manifest.json')['records']
 coverage=[]
 for r in rows:
  kind=r['kind'];group=('authentic' if kind=='real' else 'DiffuEraser')+'/'+r['clip']
  raw=(EX if r['expanded'] and kind=='edit' else PRE)/'features'/group
  memo=(EX if r['expanded'] else V)/'a_states_deterministic'/group
  counts=np.zeros(5,int);border=np.zeros(5,int)
  for p in r['masks'].values():
   gt=mask(p) if kind=='edit' else np.zeros((240,432))
   a=np.pad(gt,((0,12),(0,2))).reshape(18,14,31,14).sum((1,3)).ravel()
   den=np.pad(np.ones_like(gt),((0,12),(0,2))).reshape(18,14,31,14).sum((1,3)).ravel()
   v=a/den
   t=np.stack([v==0,(v>0)&(v<=.25),(v>.25)&(v<.75),(v>=.75)&(v<1),v==1])
   counts+=t[:,FULL].sum(1);border+=t.sum(1)-t[:,FULL].sum(1)
  for version in r['versions']:
   def present(folder):return sum((folder/f'{int(i):05}.pt').exists() for i in r['paths']) if version=='base' else 0
   coverage.append(dict(split=r['split'],kind=kind,source=r['source'],clip=r['clip'],version=version,ctx=len(r['paths']),n=len(r['ids']),regions=sum(counts),raw=present(raw),state=present(memo),**dict(zip(['U','low','mid','high','E'],counts)),edge=sum(border),edge_E=border[-1]))
 write(O/'coverage.csv',coverage)

def main():
 if not (O/'manifest.json').exists():plan()
 coverage()
 rows=read(O/'manifest.json')['records']
 freeze(O/'run_identity.json',dict(script=digest(Path(__file__)),helper=digest(Path(__file__).with_name('diagnose_msfcl_group_support_v1.py')),alignment=digest(O/'alignment.csv'),coverage=digest(O/'coverage.csv')))
 smoke='--smoke' in sys.argv
 if smoke:rows=rows[:2]+[dict(r,split='dev') for r in rows[2:4]]
 if not all(packet(r,v).exists() and packet(r,v).with_suffix('.json').exists() for r in rows for v in r['versions']):
  extract(rows)
 else:assert read(O/'config.json')['manifest']==digest(O/'manifest.json')
 dest=O/('smoke' if smoke else 'probes');dest.mkdir(exist_ok=True)
 parts=[]
 for task in TASKS:
  for key in STAGES+(['P1','P2','P3','shuffle'] if task=='B' else []):
   f=dest/f'{task}_{key}.json'
   if not f.exists():
    log('probe',task,key)
    save(f,probe(rows,task,key))
   parts.append(read(f))
   log('fit',len(parts),44,parts[-1]['fit'])
 macro,delta=aggregate(parts,dest if smoke else O)
 if smoke:
  save(dest/'status.json',dict(status='WIRING_ONLY',fit='bear',check='moto_10',both_training_sources=True,probes=len(parts),converged=sum(int(p['fit']['converged']) for p in parts)))
 else:
  report(rows,parts,macro,delta,O)
  save(O/'complete.json',dict(status='COMPLETE',probes=len(parts),invocation_seconds=time.monotonic()-START))
 log('DONE',len(parts),'smoke train-only wiring only' if smoke else 'formal')
if __name__=='__main__':main()
