"""Frozen same-content / processing conflict. No probe fitting or detector training."""
import sys,json,time,random,hashlib,itertools,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import diagnose_msfcl_retention_v1 as ret
from diagnose_msfcl_retention_v1 import *
O=ROOT/'pvst_msfcl_content_processing_conflict_v1'
R=ret.O
START=time.monotonic()
def packet(r,v):return O/'endpoint_features'/v/(r['clip']+'.npz')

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
 freeze(O/'feature_identity.json',dict(manifest=digest(O/'protocol.json'),models={str(i):digest(ex.weight(str(i),'COMPAT_C_V2')) for i in models},official=cfg,dino=ident,noise=ex.v1.WEIGHT,seed=SEED,full_cells=FULL.tolist(),bands=[1/3,2/3,1],C=1,max_iter=500,train_cells_per_frame=64,weight='balanced',bootstrap=10000))
 torch.use_deterministic_algorithms(True)
 dino=noise=None;base=models[17].base
 pos=((models[17].anchors//31)*14+7)*432+(models[17].anchors%31)*14+7
 with torch.inference_mode():
  import csv
  media_sha={(a['kind'],a['clip'],a['codec']):a['sha'] for a in csv.DictReader((R/'alignment.csv').open()) if a['reason']=='ok'}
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
      if im is None:im=rgb(orig)
      f=dict(xy.ROUTE,frame_index=i,patch_grid=a,point_rgb=torch.from_numpy(im.reshape(-1,3)),point_coordinates=torch.cat((xy.UV,torch.zeros(103680,1)),1),supervised=True)
      with v2.old.autocast():
       uu,rr,pp,gg,_=v2.old.detail(base,f)
       cc=torch.tensor([(q//31*14+7)*432+(q%31*14+7) for q in FULL],device='cuda')
       fields['center'].append(base.local.expand_detail(rr,gg[cc],uu[cc],pp[cc]).float().cpu().numpy())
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
    timings={};checks={}
    for seed,m in models.items():
     t=time.monotonic()
     handles=[]
     for round_id,layer in enumerate(m.rounds):
      def pre(module,args,round_id=round_id):
       state,temp,visual,conf,refs=args[:5]
       encoded=[module.space.encode(state),module.time.encode(temp),module.context.encode(visual)]
       q,k=module.select(state).reshape(len(state),2,8,32).unbind(1)
       query=torch.arange(4,device='cuda')
       actual=module.evidence(encoded[0][:4],encoded[1][:4],encoded[2][:4],q[:4].transpose(0,1),k[refs].permute(1,2,0),encoded[0][refs],encoded[1][refs],encoded[2][refs],conf[refs],query,refs,True)
       expected=module.space(encoded[0][:4],encoded[0][refs],True).float().sigmoid()
       checks[f'{seed}_{round_id}_online']=float((actual[1]-expected).abs().max())
       assert checks[f'{seed}_{round_id}_online']<1e-6
       for name,score,x in [('space',module.space,state),('time',module.time,temp),('context',module.context,visual)]:
        out[f'{seed}_{round_id}_{name}']=score.encode(x)[(sel[:,None]*558+torch.tensor(FULL,device='cuda')).flatten()].float().cpu().numpy().reshape(len(sel),510,256)
      handles.append(layer.register_forward_pre_hook(pre))
     with v2.old.autocast():
      m.features(B,N,idx,H,sel)
      local=B[sel]+m.local_projection(B[sel]+m.forensic(N[sel])).float()
      with v2.old.autocast():out[f'local_{seed}']=m.base.pixel(torch.cat((torch.from_numpy(out['center']).cuda(),local[:,FULL.tolist()]),-1)).float().sigmoid().cpu().numpy().squeeze(-1)
     # Confidence proxy at full-pixel center via the same frozen A head.
      centers=torch.tensor([(i//31*14+7)*432+(i%31*14+7) for i in FULL],device='cuda')
      # Local probability is recovered separately from archived local state diagnostics.
     if '--smoke' in sys.argv:
      before={k:v.copy() for k,v in out.items() if k.startswith(str(seed)+'_')}
      with v2.old.autocast():m.features(B,N,idx,H,sel)
      checks[f'{seed}_repeat']=max(float(np.max(abs(out[k]-v))) for k,v in before.items())
      assert checks[f'{seed}_repeat']==0
     for h in handles:h.remove()
     projected=m.forensic(N)
     torch.testing.assert_close(projected,N*m.forensic.weight[:,0],atol=1e-6,rtol=1e-5)
     timings[seed]=time.monotonic()-t
    assert all(np.isfinite(x).all() for x in out.values())
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,**out,ids=r['ids'],context=ids)
    dest.with_suffix('.tmp').replace(dest)
    info=dict(checks=checks,seconds=time.monotonic()-tic,round_seconds=timings,context=len(ids),targets=len(pick),new_dino=fresh,blocks_reused=reuse,mean_error=err,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),bytes=dest.stat().st_size)
    save(dest.with_suffix('.json'),info);log(info)

def plan():
 O.mkdir(exist_ok=True)
 rows=[r for r in read(R/'manifest.json')['records'] if r['kind']=='real' and r['split']=='dev']
 triples=[]
 geometry=[]
 for i,c in enumerate(FULL):
  ds=(FULL//31-c//31)**2+(FULL%31-c%31)**2
  geometry.append((i,[np.flatnonzero(ds==d) for d,n in zip(*np.unique(ds,return_counts=True)) if d>=4 and n>=4]))
 for r in rows:
  log('select',r['clip'])
  ids=sorted(map(int,r['paths']));chosen=[ids[k] for k in np.linspace(0,len(ids)-1,min(8,len(ids))).round().astype(int)]
  r['ids']=chosen;r['masks']={str(i):None for i in chosen}
  assert set(r['versions'])=={'base','h264','hevc'}
  for frame in chosen:
   image=rgb(r['paths'][str(frame)]).astype(float)
   cells=tiles(image[:,:,0]) # layout check
   desc=[];light=[];texture=[]
   for cell in FULL:
    y,x=divmod(int(cell),31);a=image[y*14:y*14+14,x*14:x*14+14]
    bins=np.array_split(np.arange(14),4)
    desc.append(np.concatenate([a[yy[:,None],xx].mean((0,1)) for yy in bins for xx in bins]))
    light.append(a.mean());texture.append(np.sqrt(np.mean(np.diff(a,axis=0)**2)+np.mean(np.diff(a,axis=1)**2)))
   desc=np.array(desc);rng=np.random.default_rng(SEED)
   legal=geometry
   for q in rng.permutation(len(legal))[:32]:
    i,groups=legal[q];group=groups[rng.integers(len(groups))];d=np.linalg.norm(desc[group]-desc[i],axis=1)
    near=group[np.lexsort((FULL[group],d))[0]];far=group[np.lexsort((FULL[group],-d))[0]]
    if d.max()==d.min():continue
    triples.append(dict(clip=r['clip'],source=r['source'],scope='expanded' if r['expanded'] else 'old',frame=frame,i=int(i),j=int(near),k=int(far),distance=int((FULL[i]//31-FULL[near]//31)**2+(FULL[i]%31-FULL[near]%31)**2),near=float(d.min()),far=float(d.max()),brightness_near=abs(light[i]-light[near]),brightness_far=abs(light[i]-light[far]),texture_near=abs(texture[i]-texture[near]),texture_far=abs(texture[i]-texture[far])))
 freeze(O/'protocol.json',dict(rows=rows,triples=triples,selection='RGB 4x4 mean colors; equal squared grid distance >=4; seed20261216',retention=digest(R/'manifest.json')))
 write(O/'triples.csv',triples)
 return rows,triples

def score(smoke=False):
 dest=O/'smoke_results' if smoke else O
 dest.mkdir(exist_ok=True)
 import torch
 from sklearn.preprocessing import StandardScaler
 p=read(O/'protocol.json');rows=p['rows'][:1] if smoke else p['rows'];triples=p['triples'];records=[]
 train=[r for r in read(R/'manifest.json')['records'] if r['kind']=='real' and r['split']=='train']
 scaler=StandardScaler()
 for r in train:
  with np.load(ret.packet(r,'base')) as f:scaler.partial_fit(f['Fstat'].reshape(-1,9))
 models={s:load_model(s) for s in [17,29]}
 for r in rows:
  packets={}
  for v in r['versions']:
   with np.load(packet(r,v)) as archive:packets[v]={k:archive[k] for k in archive.files}
  for f in packets.values():assert np.array_equal(f['ids'],r['ids'])
  edges=[t for t in triples if t['clip']==r['clip']]
  for a,b in [('base','hevc'),('base','h264'),('h264','hevc')]:
   for left,right in [(a,b),(b,a),(a,a)]:
    A,B=packets[left],packets[right]
    fi=np.array([r['ids'].index(t['frame']) for t in edges]);ii=np.array([t['i'] for t in edges]);jj=np.array([t['j'] for t in edges]);kk=np.array([t['k'] for t in edges])
    for name in ['dino','mean','stats']+[f'{s}_{h}_{c}' for s in [17,29] for h in range(4) for c in ['space','time']]:
     def value(x,y,indices):
      if name in ('dino','mean','stats'):
       field=dict(dino='F1',mean='F3',stats='Fstat')[name];u=x[field][fi,ii];v=y[field][fi,indices]
       if name=='dino':return (u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
       if name=='mean':return -abs(u[:,0]-v[:,0])
       return -np.linalg.norm((u-v)/scaler.scale_,axis=1)
      seed,h,ch=name.split('_');layer=models[int(seed)].rounds[int(h)]
      def call(c,net):
       u=torch.from_numpy(x[f'{seed}_{h}_{c}'][fi,ii]).cuda();v=torch.from_numpy(y[f'{seed}_{h}_{c}'][fi,indices]).cuda()
       with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):return net(u,v).float().cpu().numpy()
      return call(ch,getattr(layer,ch))+(call('context',layer.context) if ch=='time' else 0)
     g1,g2,g3,g4=value(A,A,jj),value(A,A,kk),value(A,B,jj),value(A,B,kk)
     for n,t in enumerate(edges):
      T=float(((g1[n]-g3[n])+(g2[n]-g4[n]))/2);V=float(((g1[n]-g2[n])+(g3[n]-g4[n]))/2);K=float(g2[n]-g3[n])
      assert abs(K-(T-V))<1e-4
      def cosine(q):
       u=A['F1'][fi[n],ii[n]];v=A['F1'][fi[n],q];return float(u@v/(np.linalg.norm(u)*np.linalg.norm(v)))
      agreement=cosine(jj[n])>=cosine(kk[n])
      local_seed=int(name.split('_')[0]) if name[0].isdigit() else 17
      p_diff=abs(float(A[f'local_{local_seed}'][fi[n],ii[n]]-B[f'local_{local_seed}'][fi[n],kk[n]]))
      records.append(dict(dino_agreement=int(agreement),local_probability_difference=p_diff,G2=float(g2[n]),G4=float(g4[n]),source=t['source'],scope=t['scope'],clip=t['clip'],frame=t['frame'],anchor=t['i'],versions=a+'_'+b,direction=left+'_'+right,score=name,T=T,V=V,K=K,near=float(g1[n]-g3[n]),far=float(g2[n]-g4[n]),conflict_win=float(g2[n]>g3[n])+.5*(g2[n]==g3[n]),far_win=float(g2[n]>g4[n])+.5*(g2[n]==g4[n]),far_abs=abs(float(g2[n]-g4[n])),tie=int(g2[n]==g4[n])))
  del packets
  log('scored',r['clip'])
 write(dest/('smoke_scores.csv' if smoke else 'scores.csv'),records)
 diagnostics=[]
 for name in sorted(set(r['score'] for r in records)):
  rs=[r for r in records if r['score']==name]
  diagnostics.append(dict(score=name,absolute_far_median=float(np.median([r['far_abs'] for r in rs])),exact_ties=float(np.mean([r['tie'] for r in rs])),within_repeat_noise=float(np.mean([r['far_abs']==0 for r in rs])),local_difference_correlation=float(np.corrcoef([r['local_probability_difference'] for r in rs],[r['G4'] for r in rs])[0,1]),dino_agreement=float(np.mean([r['dino_agreement'] for r in rs]))))
 write(dest/'diagnostics.csv',diagnostics)
 # Equal anchors, frames, clips, then sources. Seeds merged only within source.
 fields=['T','V','K','near','far','conflict_win','far_win','far_abs','tie']
 def avg(rs,keys):
  groups=defaultdict(list)
  for row in rs:groups[tuple(row[k] for k in keys)].append(row)
  return [dict(zip(keys,k),**{f:float(np.mean([x[f] for x in v])) for f in fields}) for k,v in groups.items()]
 source=records
 for keys in [['source','scope','clip','frame','versions','direction','score'],['source','scope','clip','versions','direction','score'],['source','scope','versions','direction','score']]:source=avg(source,keys)
 write(dest/'source_directions.csv',source)
 both=[r for r in records if r['direction'].split('_')[0]!=r['direction'].split('_')[1]]
 for r in both:r['method']='_'.join(r['score'].split('_')[1:]) if r['score'][0].isdigit() else r['score']
 source=both
 for keys in [['source','scope','clip','frame','anchor','versions','score','method'],['source','scope','clip','frame','versions','score','method'],['source','scope','clip','versions','score','method'],['source','scope','versions','score','method'],['source','scope','versions','method']]:source=avg(source,keys)
 write(dest/'source.csv',source)
 aligned=[r for r in both if r['dino_agreement']]
 for keys in [['source','scope','clip','frame','anchor','versions','score','method'],['source','scope','clip','frame','versions','score','method'],['source','scope','clip','versions','score','method'],['source','scope','versions','score','method'],['source','scope','versions','method']]:aligned=avg(aligned,keys)
 write(dest/'dino_aligned_source.csv',aligned)
 macro=avg(source,['versions','method']);write(dest/'macro.csv',macro)
 stats=[]
 for v,m in sorted(set((r['versions'],r['method']) for r in source)):
  for scope in ['old','expanded','combined']:
   rs=[r for r in source if r['versions']==v and r['method']==m and (scope=='combined' or r['scope']==scope)]
   if not rs:continue
   for f in fields:
    x=np.array([r[f] for r in rs]);ci=np.percentile(np.random.default_rng(SEED).choice(x,(10000,len(x))).mean(1),[2.5,97.5])
    loo=[np.delete(x,i).mean() for i in range(len(x))] if len(x)>1 else x
    stats.append(dict(versions=v,method=m,scope=scope,metric=f,mean=x.mean(),lo=ci[0],hi=ci[1],positive=int(sum(x>0)),zero=int(sum(x==0)),negative=int(sum(x<0)),loo_min=min(loo),loo_max=max(loo)))
 write(dest/'intervals.csv',stats)
 contrasts=[]
 for v in ['base_hevc','base_h264','h264_hevc']:
  for ref in ['dino','mean','stats']:
   a={r['source']:r['far_win'] for r in source if r['versions']==v and r['method']=='3_space'}
   b={r['source']:r['far_win'] for r in source if r['versions']==v and r['method']==ref}
   x=np.array([a[k]-b[k] for k in sorted(a.keys()&b.keys())])
   ci=np.percentile(np.random.default_rng(SEED).choice(x,(10000,len(x))).mean(1),[2.5,97.5])
   contrasts.append(dict(versions=v,contrast='round4space-'+ref,mean=x.mean(),lo=ci[0],hi=ci[1],up=int(sum(x>0)),tie=int(sum(x==0)),down=int(sum(x<0))))
 write(dest/'far_win_contrasts.csv',contrasts)
 lines=['# 内容与处理历史冲突诊断','核心工作为冻结端点历史后比较同处理和异处理伙伴，主终点为第四轮 space 原始兼容 logit。','实际数据流为各版本独立完整前向，截取评分前256维编码端点，离线调用原评分函数；不写回跨版本消息。','本任务只涉及同源真实画面的全局转码差异，不能证明局部生成机制或像素定位收益。','|版本对|评分|T|V|K|远内容同处理胜率|冲突胜率|','|---|---|---:|---:|---:|---:|---:|']
 for r in macro:lines.append('|{versions}|{method}|{T:.6g}|{V:.6g}|{K:.6g}|{far_win:.3%}|{conflict_win:.3%}|'.format(**r))
 lines+=['详细种子和双向结果见 source_directions.csv，来源等权及Bootstrap与逐一删除范围见 intervals.csv。','同版本空白行 T 应严格等于零；兼容 logit 无候选依赖。人为指定伙伴通常并非正式8锚点候选，实际候选复算记录见端点包 JSON。','原格均值映射无偏置，九统计定义和训练来源标准化完全复用 retention_v1。DINO与固定距离不依赖种子。']
 (dest/('smoke_report.md' if smoke else 'report.md')).write_text('\n'.join(lines))
 save(O/('smoke_score.json' if smoke else 'complete.json'),dict(status='SCORED',seconds=time.monotonic()-START))

def main():
 rows,triples=plan() if not (O/'protocol.json').exists() else (read(O/'protocol.json')['rows'],read(O/'protocol.json')['triples'])
 if '--smoke' in sys.argv:rows=rows[:1]
 extract(rows)
 if '--smoke' in sys.argv:score(True);save(O/'smoke.json',dict(status='TAKEOUT_AND_SCORE_SMOKE',rows=len(rows)))
 else:score()
if __name__=='__main__':main()
