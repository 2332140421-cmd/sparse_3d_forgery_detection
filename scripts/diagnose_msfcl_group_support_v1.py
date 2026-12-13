"""Frozen MSFCL first-round support diagnostic. No frontend extraction or model training."""
import argparse,csv,json,time,hashlib,random,warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import expit
import sys
# Executed as a repository script, not an installed package.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

BASE=Path('/media/njupt/8FCD3869E2FAB06F/chenyh')
ROOT=BASE/'data/sparse_3d_forgery_detection/derived'
V=ROOT/'pvst_diffueraser_forensic_compatibility_v2';EX=ROOT/'pvst_diffueraser_forensic_compatibility_v2_expanded_eval_v1'
OUT=ROOT/'pvst_msfcl_group_support_probe_v1'
CELL=np.arange(240)[:,None]//14*31+np.arange(432)[None,:]//14
DEN=np.bincount(CELL.ravel(),minlength=558)
STATS=['mean','std','p10','p50','p90']
SUPPORT_NAMES=[f'{kind}_{scope}_{stat}' for kind in ['space','time'] for scope in ['same','cross'] for stat in STATS]
COVER_NAMES=['same_count','cross_count','cross_frames','missing_same','missing_cross']

def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=True));tmp.replace(p)
def write(p,rs):
 if not rs:return
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tiles(a):return np.stack([np.bincount(CELL.ravel(),weights=f.ravel(),minlength=558)/DEN for f in a])
def five(a):
 # population standard deviation, exact unweighted quantiles; empty stays missing.
 if a.shape[-1]==0:return np.full(a.shape[:-1]+(5,),np.nan)
 return np.stack([np.nanmean(a,axis=-1),np.nanstd(a,axis=-1),*np.nanpercentile(a,[10,50,90],axis=-1)],-1)
def summarize_edges(scores,query_context,ref_context,query_ids,ref_ids):
 """Actual candidate edges only. Cross-frame statistics use equal frame weights."""
 valid=query_ids[:,None]!=ref_ids[None,:];same=query_context[:,None]==ref_context[None,:]
 own=np.where(valid&same,scores,np.nan)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning);a=five(own)
  # 8 original anchors per reference frame, in chronological frame order.
  frame=np.nanmean(np.where(valid&~same,scores,np.nan).reshape(len(scores),-1,8),axis=-1)
  b=five(frame)
 n=(valid&same).sum(1);nc=(valid&~same).sum(1);nf=np.isfinite(frame).sum(1)
 return np.c_[a,b],np.c_[n,nc,nf,n==0,nc==0]

def plan():
 cfg=json.load(open(V/'config.json'));assert all(digest(Path(f))==h for f,h in cfg['code'].items())
 p=json.load(open(V/'protocol.json'));m=json.load(open(EX/'manifest.json'))
 train=p['sets']['train'];sources=sorted(set(r['source'] for r in train));chosen=sorted(random.Random(17029).sample(sources,64));training=[]
 for s in chosen:
  row=min((r for r in train if r['source']==s),key=lambda r:r['clip']);assert len(row['targets'])<=8;training.append(dict(scope='TRAIN',row=row))
 dev=[dict(scope='OLD_DEV',row=r,index=j) for j,r in enumerate(m['old'])]+[dict(scope='EXPANDED',row=r,index=j) for j,r in enumerate(m['expanded'])]
 roles=[set(chosen),{r['row']['source'] for r in dev},set(p['protected_sources']),{r['source'] for r in p['sets']['calibration']}];assert sum(map(len,roles))==len(set.union(*roles))
 assert [sum(len(x['row']['targets']) for x in dev if x['scope']==s) for s in ['OLD_DEV','EXPANDED']]==[472,852]
 items=training+dev
 missing=[]
 for item in items:
  r=item['row'];expanded=item['scope']=='EXPANDED';state_root=EX if expanded else V;feature_root=EX if expanded else ROOT/'pvst_diffueraser_forensic_compatibility_v1'
  for i,_ in r['frames']:
   for f in [state_root/'a_states_deterministic'/r['id']/f'{i:05}.pt',feature_root/'features'/r['id']/f'{i:05}.pt']:
    if not f.exists():missing.append(str(f))
 frozen=dict(version=1,seeds=[17,29],sample_seed=17029,training_sources=chosen,items=items,local_threshold=.5,local_score='mean sigmoid(pixel local logits)',local_feature='1024-dim pre-relation decoded local state B+local_projection(B+forensic(noise))',support='first-round raw compatibility logits; cross references averaged within frame then frames equal weighted',support_names=SUPPORT_NAMES,coverage_names=COVER_NAMES,probe=dict(C=1.,solver='lbfgs',max_iter=300,tol=1e-4,class_weight='balanced',train_per_class_per_frame=128,matching_logit_caliper=.1),formal_code=cfg['code'],protocol_sha=digest(V/'protocol.json'),expanded_manifest_sha=digest(EX/'manifest.json'),missing=missing)
 dest=OUT/'protocol.json'
 if dest.exists():assert json.load(open(dest))==frozen,'Frozen plan changed'
 else:save(dest,frozen)
 if missing:raise RuntimeError(f'{len(missing)} cached inputs missing; no extraction fallback. See protocol.json')
 return frozen,p

def load_model(seed):
 import torch
 from research_tools.xyz_pilot import expanded_v2
 torch.set_num_threads(4);torch.empty(1,device='cuda').add_(1);torch.cuda.synchronize()
 return expanded_v2.model_for(str(seed),'COMPAT_C_V2')

def archived(item,seed):
 r=item['row'];return V/str(seed)/'COMPAT_C_V2'/f"evaluation_{item['index']:03}.npz" if item['scope']=='OLD_DEV' else EX/'predictions'/str(seed)/'COMPAT_C_V2'/f"{r['clip']}.npz"

def extract(model,p,item,seed,dest,pilot=False):
 import torch
 from unittest.mock import patch
 from research_tools.xyz_pilot import compatibility_v2_run as v2
 start=time.monotonic();r=item['row'];expanded=item['scope']=='EXPANDED';fr=EX if expanded else ROOT/'pvst_diffueraser_forensic_compatibility_v1';sr=EX if expanded else V
 pp=dict(p)
 if expanded:pp['cache_routes']={f"{r['id']}/{i}":str(fr/'features'/r['id']/f'{i:05}.pt') for i,_ in r['frames']}
 assert all((sr/'a_states_deterministic'/r['id']/f'{i:05}.pt').exists() for i,_ in r['frames'])
 torch.cuda.reset_peak_memory_stats()
 with patch.object(v2,'OUT',sr),patch.object(v2.v1,'OUT',fr),patch.object(v2.core,'atomic_torch',side_effect=RuntimeError('Formal cache is read-only; no fallback writes')),torch.inference_mode():
  inp,detail,prep=v2.prepare(model,pp,r)
  blocks,noise,ids,references,selected=inp
  assert all(torch.isfinite(x).all() for x in [blocks,noise,references])
  frames=np.array([i for i,_ in v2.targets(r)])
  with v2.old.autocast():
   # Same equations as CompatibilityV2.features before round zero.
   raw=blocks+model.forensic(noise);local=blocks[selected]+model.local_projection(raw[selected]).float();z=raw.to(torch.bfloat16)
   temporal=model.temporal(z,ids).reshape(-1,1024);state=z.reshape(-1,1024);visual=blocks.to(z.dtype).reshape(-1,1024);layer=model.rounds[0]
   s=layer.space.encode(state);t=layer.time.encode(temporal);v=layer.context.encode(visual)
   refs=(torch.arange(len(ids),device='cuda')[:,None]*558+model.anchors).flatten();query=(selected[:,None]*558+torch.arange(558,device='cuda')).flatten()
   confidence=1-model.base.pixel(torch.cat((references,blocks[:,model.anchors]+model.local_projection(raw[:,model.anchors]).float()),-1)).float().sigmoid().flatten()
   local_logits=torch.stack([v2.old.decode(model.base,model.base.pixel,f,ls) for f,ls in zip(detail,local)])
   qs=[];weighted=[];first_scores=None;cover=None
   qk=layer.select(state).reshape(len(state),2,8,32);rk=qk[refs,1].permute(1,2,0).contiguous()
   for start_q in range(0,len(query),512):
    qq=query[start_q:start_q+512];sp=layer.space(s[qq],s[refs],True).float();tm=(layer.time(t[qq],t[refs],True)+layer.context(v[qq],v[refs],True)).float()
    assert torch.isfinite(sp).all() and torch.isfinite(tm).all()
    ss,cc=summarize_edges(sp.cpu().numpy(),(qq//558).cpu().numpy(),(refs//558).cpu().numpy(),qq.cpu().numpy(),refs.cpu().numpy())
    tt,check=summarize_edges(tm.cpu().numpy(),(qq//558).cpu().numpy(),(refs//558).cpu().numpy(),qq.cpu().numpy(),refs.cpu().numpy());assert np.array_equal(cc,check)
    qs.append(np.c_[ss,tt,cc]);valid=qq[:,None]!=refs
    aa=((qk[qq,0].transpose(0,1)@rk).float()/32**.5).masked_fill(~valid,-torch.inf).softmax(-1).mean(0);ww=aa*confidence*valid;den=ww.sum(-1)
    weighted.append(torch.stack(((ww*sp).sum(-1)/den.clamp_min(1e-6),(ww*tm).sum(-1)/den.clamp_min(1e-6),den),-1).cpu().numpy())
    if first_scores is None:first_scores=(sp.sigmoid().cpu().numpy(),tm.sigmoid().cpu().numpy())
   stats=np.concatenate(qs).astype(np.float32);ll=local_logits.cpu().numpy();assert np.isfinite(ll).all()
   errors={}
   if item['scope']!='TRAIN':
    with np.load(archived(item,seed)) as a:
     gt=a['gt'].copy();assert np.array_equal(a['frame'],frames) and np.array_equal(a['context_frames'],ids.cpu().numpy())
     diff=np.abs(ll-a['local']);errors['local']=dict(max=float(diff.max()),mean=float(diff.mean()));assert diff.max()<1e-4
   else:gt=v2.gt_for(r).cpu().numpy()
   if pilot:
    ff,loc,info=v2.forward(model,inp,detail,trace=True)
    with np.load(archived(item,seed)) as a:
     errors['final']=dict(max=float(np.abs(ff.cpu().numpy()-a['z']).max()),mean=float(np.abs(ff.cpu().numpy()-a['z']).mean()))
     assert errors['final']['max']<1e-4
    # First chunk is 512 of the formally traced 558 queries.
    errors['first_space']=float(np.abs(first_scores[0]-info['trace'][0,:512,:,0].cpu().numpy()).max());errors['first_time']=float(np.abs(first_scores[1]-info['trace'][0,:512,:,1].cpu().numpy()).max());assert max(errors['first_space'],errors['first_time'])<1e-6
  prob=tiles(expit(ll));logit=tiles(ll);fg=tiles(gt)*DEN;kinds=np.where(fg==0,0,np.where(20*fg>=19*DEN,1,-1)).astype(np.int8)
  np.savez(dest,frame=frames,context_frames=ids.cpu().numpy(),kind=kinds,local_probability=prob.astype(np.float32),local_logit=logit.astype(np.float32),local_feature=local.float().cpu().numpy(),support=stats[:,:20].reshape(len(frames),558,20),coverage=stats[:,20:].reshape(len(frames),558,5),weighted=np.concatenate(weighted).reshape(len(frames),558,3),foreground_count=fg.astype(np.int32))
 torch.cuda.synchronize();record=dict(seed=seed,clip=r['clip'],scope=item['scope'],context=len(ids),targets=len(frames),prepare_seconds=prep,seconds=time.monotonic()-start,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),archive_errors=errors)
 save(dest.with_suffix('.json'),record);print('EXTRACT',record,flush=True);return record

def operating(y,score,budget):
 order=np.argsort(-score,kind='stable');s=np.asarray(score)[order];y=np.asarray(y)[order];ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1];fp=np.cumsum(y==0)[ends];tp=np.cumsum(y==1)[ends];N=(y==0).sum();P=(y==1).sum();ok=np.flatnonzero(fp<=budget*N)
 if not len(ok):return dict(fpr=0.,recall=0.,threshold=float('inf'))
 k=ok[-1];return dict(fpr=float(fp[k]/N),recall=float(tp[k]/P),threshold=float(s[ends[k]]))

def metric(y,s):
 from sklearn.metrics import roc_auc_score,average_precision_score
 if len(set(y))<2:return dict(valid=False,AP=np.nan,AUROC=np.nan,prevalence=float(np.mean(y)),P=int(sum(y)),N=int(sum(y==0)))
 out=dict(valid=True,AP=float(average_precision_score(y,s)),AUROC=float(roc_auc_score(y,s)),prevalence=float(np.mean(y)),P=int(sum(y)),N=int(sum(y==0)))
 for name,b in [('005',.005),('01',.01)]:out.update({k+'_'+name:v for k,v in operating(y,s,b).items()})
 return out

def match_nearest(frame,cell,logit,y,caliper=.1):
 """Fixed FN frame/cell order; same-frame TN first; no replacement within video."""
 used=set();out=[]
 for i in sorted(np.flatnonzero(y==1),key=lambda i:(frame[i],cell[i])):
  available=np.array([j for j in np.flatnonzero(y==0) if j not in used],dtype=int)
  if not len(available):break
  dist=np.abs(logit[available]-logit[i]);ok=dist<=caliper
  if not ok.any():continue
  available=available[ok];dist=dist[ok];same=frame[available]==frame[i]
  if same.any():available=available[same];dist=dist[same]
  k=np.lexsort((cell[available],frame[available],dist))[0];j=int(available[k]);used.add(j);out.append((int(i),j))
 return np.array(out,dtype=int).reshape(-1,2)

def columns(name):
 control=name.endswith('_C');base=name.split('_')[0];sel=[0]
 if base in ['P1','P2','P3']:sel+=list(range(1,1025))
 if base in ['P2','P3']:sel+=list(range(1025,1035)) # space same 5, time same 5
 if base=='P3':sel+=list(range(1035,1045))
 if control:sel+=list(range(1045,1050))
 return sel

def matrix(a,mask):
 support=a['support'].reshape(-1,20);same=np.c_[support[:,:5],support[:,10:15]];cross=np.c_[support[:,5:10],support[:,15:20]]
 return np.c_[a['local_logit'].reshape(-1,1),a['local_feature'].reshape(-1,1024),same,cross,a['coverage'].reshape(-1,5)][mask]

def probes(plan):
 from sklearn.pipeline import make_pipeline
 from sklearn.impute import SimpleImputer
 from sklearn.preprocessing import StandardScaler
 from sklearn.linear_model import LogisticRegression
 from sklearn.exceptions import ConvergenceWarning
 import joblib
 allmetrics=[];matches=[];coverage=[];desc=[];fitlog=[];clip_matched=[];OUT.joinpath('probes').mkdir(exist_ok=True)
 for seed in [17,29]:
  X=[];Y=[];source=[]
  for item in plan['items']:
   if item['scope']!='TRAIN':continue
   r=item['row'];path=OUT/'regions'/str(seed)/(r['clip']+'.npz')
   with np.load(path) as a:
    keep=[];rng=np.random.default_rng(17029)
    kind=a['kind'];normal=a['local_probability']<.5
    for t in range(len(kind)):
     for k in [0,1]:
      inds=np.flatnonzero((kind[t]==k)&normal[t]);inds=np.sort(rng.choice(inds,min(len(inds),128),replace=False));keep.extend((t*558+inds).tolist())
    if not keep:continue
    X.append(matrix(a,np.array(keep,dtype=int)));Y.extend(kind.ravel()[keep].tolist());source.extend([r['source']]*len(keep))
  X=np.concatenate(X);Y=np.array(Y);source=np.array(source);counts={s:sum(source==s) for s in set(source)};weights=np.array([len(source)/len(counts)/counts[s] for s in source]);fits={};write(OUT/f'training_counts_{seed}.csv',[dict(source=s,samples=counts[s],FN=int(sum((source==s)&(Y==1))),TN=int(sum((source==s)&(Y==0)))) for s in sorted(counts)])
  print('FIT DATA',seed,X.shape,'positive',int(sum(Y)),'sources',len(counts),flush=True)
  for name in ['P0','P1','P2','P3','P0_C','P1_C','P2_C','P3_C']:
   saved=OUT/'probes'/f'{seed}_{name}.joblib';meta=saved.with_suffix('.json')
   if saved.exists() and meta.exists():
    fits[name]=joblib.load(saved);fitlog.append(json.load(open(meta)));print('REUSE FIT',seed,name,flush=True);continue
   print('FIT START',seed,name,flush=True);start=time.monotonic();model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=False),StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=300,tol=1e-4,class_weight='balanced',random_state=17));sel=columns(name)
   with warnings.catch_warnings(record=True) as warn:model.fit(X[:,sel],Y,logisticregression__sample_weight=weights)
   fits[name]=model;joblib.dump(model,OUT/'probes'/f'{seed}_{name}.joblib');fitlog.append(dict(seed=seed,probe=name,samples=len(Y),positive=int(sum(Y)),sources=len(counts),features=len(sel),transformed_features=int(model[-1].coef_.shape[1]),all_missing_training_columns=int(np.isnan(X[:,sel]).all(0).sum()),seconds=time.monotonic()-start,iterations=int(model[-1].n_iter_[0]),converged=bool(model[-1].n_iter_[0]<300 and not any(isinstance(w.message,ConvergenceWarning) for w in warn)),warnings='; '.join(str(w.message) for w in warn),training_AP=metric(Y,model.decision_function(X[:,sel]))['AP']));save(meta,fitlog[-1]);print('FIT',fitlog[-1],flush=True)
  del X
  source_scores=defaultdict(list)
  for item in plan['items']:
   if item['scope']=='TRAIN':continue
   r=item['row'];path=OUT/'regions'/str(seed)/(r['clip']+'.npz')
   with np.load(path) as a:
    kind=a['kind'];normal=a['local_probability']<.5;mask=((kind>=0)&normal).ravel();ix=np.flatnonzero(mask);y=kind.ravel()[ix];xx=matrix(a,ix);fr=np.repeat(a['frame'],558)[ix];cell=np.tile(np.arange(558),len(kind))[ix];loc=a['local_logit'].ravel()[ix]
    coverage.append(dict(scope=item['scope'],seed=seed,source=r['source'],clip=r['clip'],TP=int(((kind==1)&~normal).sum()),FN=int(((kind==1)&normal).sum()),FP=int(((kind==0)&~normal).sum()),TN=int(((kind==0)&normal).sum()),mixed=int((kind<0).sum()),pure_E=int((kind==1).sum()),pure_U=int((kind==0).sum()),E_pixels=int(a['foreground_count'][kind==1].sum()),all_E_pixels=int(a['foreground_count'].sum()),missing_same=int(a['coverage'][...,3].sum()),missing_cross=int(a['coverage'][...,4].sum())))
    scores={name:fits[name].decision_function(xx[:,columns(name)]) for name in fits};source_scores[r['source']].append((item['scope'],r['clip'],y,scores));paired=match_nearest(fr,cell,loc,y)
    if len(set(y))==2:
     for suffix in ['', '_C']:
      names=[f'P{k}'+suffix for k in range(4)]
      for tag,budget in [('005',.005),('01',.01)]:
       common=min(operating(y,scores[name],budget)['fpr'] for name in names)
       for name in names:clip_matched.append(dict(seed=seed,source=r['source'],clip=r['clip'],probe=name,budget=tag,common_budget=common,**operating(y,scores[name],common)))
    np.savez(OUT/'probes'/f'{seed}_{r["clip"]}_scores.npz',frame=fr,cell=cell,y=y,local_logit=loc,matched_pairs=paired,**scores)
    for name,score in scores.items():
     if len(paired):
      diff=score[paired[:,0]]-score[paired[:,1]];delta=loc[paired[:,0]]-loc[paired[:,1]]
      matches.append(dict(seed=seed,scope=item['scope'],source=r['source'],clip=r['clip'],probe=name,FN=int(sum(y)),matched=len(paired),coverage=len(paired)/sum(y),logit_abs_median=float(np.median(abs(delta))),logit_abs_p90=float(np.percentile(abs(delta),90)),win=float(np.mean((diff>0)+.5*(diff==0))),local_FN_before_mean=float(loc[y==1].mean()),local_TN_before_mean=float(loc[y==0].mean()),local_FN_matched_mean=float(loc[paired[:,0]].mean()),local_TN_matched_mean=float(loc[paired[:,1]].mean()),**{SUPPORT_NAMES[k]+'_FN_minus_TN':float(np.nanmean(a['support'].reshape(-1,20)[ix[paired[:,0]],k]-a['support'].reshape(-1,20)[ix[paired[:,1]],k])) for k in range(20)}))
    for k in [0,1]:
     for pred in [False,True]:
      m=(kind==k)&(normal!=pred)
      if m.any():desc.append(dict(seed=seed,source=r['source'],clip=r['clip'],label=('TN' if k==0 else 'FN') if not pred else ('FP' if k==0 else 'TP'),regions=int(m.sum()),**{SUPPORT_NAMES[j]:float(np.nanmean(a['support'][m,j])) for j in range(20)}))
   print('SCORE',seed,r['clip'],len(y),'matches',len(paired),flush=True)
  # Source grouping averages clip metrics, not concatenate clips to reweight a source.
  for source,parts in source_scores.items():
   for name in fits:
    clipmetrics=[metric(y,scores[name]) for scope,clip,y,scores in parts];valid=[m for m in clipmetrics if m['valid']]
    base=dict(seed=seed,source=source,scope=parts[0][0],probe=name,valid=bool(valid),valid_clips=len(valid),clips=len(parts),P=sum(m['P'] for m in clipmetrics),N=sum(m['N'] for m in clipmetrics))
    if valid:base.update({k:float(np.mean([m[k] for m in valid])) for k in ['AP','AUROC','prevalence','fpr_005','recall_005','fpr_01','recall_01']})
    for tag in ['005','01']:
     rr=[m for m in clip_matched if m['seed']==seed and m['source']==source and m['probe']==name and m['budget']==tag];base['matched_recall_'+tag]=float(np.mean([m['recall'] for m in rr])) if rr else np.nan;base['matched_fpr_'+tag]=float(np.mean([m['fpr'] for m in rr])) if rr else np.nan
    allmetrics.append(base)
  # Pooled natural region diagnostic, explicitly distinct from source macro.
  for name in fits:
   y=np.concatenate([y for parts in source_scores.values() for _,_,y,_ in parts]);sc=np.concatenate([scores[name] for parts in source_scores.values() for _,_,_,scores in parts]);allmetrics.append(dict(seed=seed,source='__POOLED__',scope='COMBINED',probe=name,**metric(y,sc)))
 source_coverage=[]
 for seed,source in sorted(set((r['seed'],r['source']) for r in coverage)):
  rr=[r for r in coverage if r['seed']==seed and r['source']==source];source_coverage.append(dict(seed=seed,source=source,scope=rr[0]['scope'],clips=len(rr),**{k:sum(r[k] for r in rr) for k in ['TP','FN','FP','TN','mixed','pure_E','pure_U','E_pixels','all_E_pixels']},has_FN_and_TN=bool(sum(r['FN'] for r in rr)>0 and sum(r['TN'] for r in rr)>0)))
 write(OUT/'source_coverage.csv',source_coverage)
 write(OUT/'matched_fpr_clips.csv',clip_matched)
 write(OUT/'source_metrics.csv',allmetrics);write(OUT/'matched_confidence.csv',matches);write(OUT/'region_coverage.csv',coverage);write(OUT/'descriptive_TP_FN_FP_TN.csv',desc);write(OUT/'fit_log.csv',fitlog)
 summarize_results(allmetrics,matches)


def summarize_results(metrics,matches):
 means=[];deltas=[];bootstrap=[]
 for scope in ['OLD_DEV','EXPANDED','COMBINED']:
  for seed in [17,29]:
   for name in ['P0','P1','P2','P3','P0_C','P1_C','P2_C','P3_C']:
    rr=[r for r in metrics if r['seed']==seed and r['probe']==name and r['source']!='__POOLED__' and r['valid'] and (scope=='COMBINED' or r['scope']==scope)]
    means.append(dict(scope=scope,seed=seed,probe=name,sources=len(rr),**{k:float(np.mean([r[k] for r in rr])) if rr else np.nan for k in ['AP','AUROC','prevalence','fpr_005','recall_005','fpr_01','recall_01','matched_recall_005','matched_fpr_005']}))
  for left,right in [('P1','P0'),('P2','P1'),('P3','P2'),('P3','P1'),('P1_C','P0_C'),('P2_C','P1_C'),('P3_C','P2_C'),('P3_C','P1_C')]:
   rr=[]
   for seed in [17,29]:
    a={r['source']:r for r in metrics if r['seed']==seed and r['probe']==left and r['valid'] and r['source']!='__POOLED__' and (scope=='COMBINED' or r['scope']==scope)};b={r['source']:r for r in metrics if r['seed']==seed and r['probe']==right and r['valid'] and r['source']!='__POOLED__'}
    for src in sorted(a.keys()&b.keys()):
     rec=dict(scope=scope,seed=seed,comparison=left+'-'+right,source=src,**{k:a[src][k]-b[src][k] for k in ['AP','AUROC','recall_005','recall_01','fpr_005','fpr_01','matched_recall_005']});rr.append(rec);deltas.append(rec)
   for k in ['AP','AUROC','recall_005','recall_01','matched_recall_005']:
    paired_sources=[src for src in sorted(set(r['source'] for r in rr)) if len(set(r['seed'] for r in rr if r['source']==src))==2];values=np.array([np.mean([r[k] for r in rr if r['source']==src]) for src in paired_sources]);rng=np.random.default_rng(17029)
    if len(values):
     ci=np.percentile(values[rng.integers(len(values),size=(10000,len(values)))].mean(1),[2.5,97.5]);bootstrap.append(dict(scope=scope,comparison=left+'-'+right,metric=k,sources=len(values),mean=float(values.mean()),low=float(ci[0]),high=float(ci[1]),improve=int(sum(values>0)),tie=int(sum(values==0)),decline=int(sum(values<0)),without_largest=float(np.delete(values,np.argmax(values)).mean()) if len(values)>1 else np.nan))
 paired_means=[]
 for scope in ['OLD_DEV','EXPANDED','COMBINED']:
  for name in ['P0','P1','P2','P3','P0_C','P1_C','P2_C','P3_C']:
   rr=[r for r in metrics if r['source']!='__POOLED__' and r['valid'] and r['probe']==name and (scope=='COMBINED' or r['scope']==scope)];names=[src for src in sorted(set(r['source'] for r in rr)) if len(set(r['seed'] for r in rr if r['source']==src))==2];paired_means.append(dict(scope=scope,probe=name,sources=len(names),**{k:float(np.mean([np.mean([r[k] for r in rr if r['source']==src]) for src in names])) if names else np.nan for k in ['AP','AUROC','prevalence','fpr_005','recall_005','fpr_01','recall_01','matched_recall_005','matched_fpr_005']}))
 write(OUT/'paired_macro.csv',paired_means)
 write(OUT/'macro.csv',means);write(OUT/'source_deltas.csv',deltas);write(OUT/'bootstrap.csv',bootstrap)
 lines=['# MSFCL 群体支持漏检诊断结果','本轮仅固定权重取数、CPU线性探针，无MSFCL更新。主表是区域FN对TN诊断，不是像素定位成绩。','|种子|探针|来源|区域AP|AUROC|实际TN FPR|FN恢复率|','|---|---|---|---|---|---|---|']
 for r in means:
  if r['scope']=='COMBINED':lines.append(f"|{r['seed']}|{r['probe']}|{r['sources']}|{r['AP']:.6f}|{r['AUROC']:.6f}|{r['fpr_005']:.6f}|{r['recall_005']:.6f}|")
 lines+=['计数/自然类比例及无双类来源见region_coverage.csv，标准化和缺失填补只在训练64来源拟合。C后缀是所有条件共享覆盖变量的控制版本。配对置信度见matched_confidence.csv；两种子来源内配对Bootstrap见bootstrap.csv。无双类来源不计算AP/AUROC；所有有效来源均保留。','群体支持只覆盖每帧8个锚点。time分数本身包含全片条件；P3−P2不解释为纯时间因果贡献。线性探针收益不等于像素定位改善，失败也不排除非线性读出。']
 lines+=['## 支持增量与来源一致性','下列区间基于两个种子均有效的共同来源，先来源内平均，再以来源配对Bootstrap10000次（seed17029）；不是以区域为独立样本。']
 for r in bootstrap:
  if r['scope']=='COMBINED' and r['metric'] in ['AP','recall_005','matched_recall_005']:
   lines.append(f"{r['comparison']} {r['metric']}: mean={r['mean']:+.6f}, CI=[{r['low']:+.6f},{r['high']:+.6f}], sources={r['sources']}, up/tie/down={r['improve']}/{r['tie']}/{r['decline']}, without_largest={r['without_largest']:+.6f}")
 lines+=['## 局部置信度匹配（先片、后来源等权）']
 for seed in [17,29]:
  for name in ['P0','P1','P2','P3','P0_C','P1_C','P2_C','P3_C']:
   rr=[r for r in matches if r['seed']==seed and r['probe']==name];names=sorted(set(r['source'] for r in rr));win=np.mean([np.mean([r['win'] for r in rr if r['source']==src]) for src in names]) if names else np.nan
   lines.append(f"seed={seed}, {name}: matched={sum(r['matched'] for r in rr)}, eligible_FN={sum(r['P'] for r in metrics if r['seed']==seed and r['probe']==name and r['source']!='__POOLED__')}, sources={len(names)}, win={win:.6f}; see matched_confidence.csv for caliper coverage and support differences")
 lines+=['无匹配的视频不写入配对胜率均值；完整FN分母取region_coverage.csv，不将无匹配视频遗漏成高覆盖。P3−P2只是新增跨帧参考统计；same-frame time分数本身已由全片描述器条件化。','归因边界：主要看P2−P1/P3−P1在覆盖变量受控版本、同局部置信度匹配和来源敏感性中是否保留。若只在P0对照有效而P1之后消失，不能说支持超过了局部区域表征；若只未受控版本有效，不排除参考覆盖捷径。即使所有读数有增量，也只支持候选统计的线性可读性，不能称为实际像素定位收益或建议直接加入正式模型。无增量时不能区分兼容分数本身、固定锚点覆盖和线性统计读出能力。']
 (OUT/'result_report.md').write_text('\n\n'.join(lines))


def main(action):
 frozen,p=plan();(OUT/'regions').mkdir(exist_ok=True)
 identity=dict(script_sha256=digest(Path(__file__)),protocol_sha256=digest(OUT/'protocol.json'),weights={str(seed):dict(path=str(V/str(seed)/'COMPAT_C_V2/epoch03.pt'),sha256=digest(V/str(seed)/'COMPAT_C_V2/epoch03.pt')) for seed in [17,29]})
 ident=OUT/'execution_identity.json'
 if ident.exists():assert json.load(open(ident))==identity,'Diagnostic script changed; do not mix caches silently'
 else:save(ident,identity)
 if action=='pilot':
  item=next(x for x in frozen['items'] if x['scope']=='OLD_DEV' and x['row']['clip']=='D09_2');model=load_model(17);dest=OUT/'regions/17/D09_2.npz';dest.parent.mkdir(exist_ok=True);rec=extract(model,p,item,17,dest,True);save(OUT/'takeout_pilot.json',rec);return
 if (OUT/'complete.json').exists():print('Already complete; preserving prior diagnostic.',flush=True);return
 for seed in [17,29]:
  model=load_model(seed)
  for i,item in enumerate(frozen['items']):
   dest=OUT/'regions'/str(seed)/(item['row']['clip']+'.npz');dest.parent.mkdir(exist_ok=True)
   if dest.exists() and dest.with_suffix('.json').exists():print('REUSE',seed,i+1,len(frozen['items']),dest,flush=True);continue
   print('TAKEOUT',seed,i+1,len(frozen['items']),item['row']['clip'],flush=True);extract(model,p,item,seed,dest)
  del model
  import torch
  torch.cuda.empty_cache()
 save(OUT/'status.json',dict(stage='probe_fitting',new_model_updates=0));overlap(frozen);probes(frozen);visual_examples(frozen);save(OUT/'complete.json',dict(status='COMPLETE',model_training_updates=0))

def overlap(plan):
 rows=[]
 for item in plan['items']:
  if item['scope']=='TRAIN':continue
  r=item['row'];sets=[]
  for seed in [17,29]:
   with np.load(OUT/'regions'/str(seed)/(r['clip']+'.npz')) as a:
    kind=a['kind'];normal=a['local_probability']<.5;sets.append({name:set(zip(np.repeat(a['frame'],558)[m.ravel()].tolist(),np.tile(np.arange(558),len(kind))[m.ravel()].tolist())) for name,m in [('FN',(kind==1)&normal),('TN',(kind==0)&normal),('FP',(kind==0)&~normal),('TP',(kind==1)&~normal)]})
  for name in sets[0]:
   x,y=sets[0][name],sets[1][name];rows.append(dict(scope=item['scope'],source=r['source'],clip=r['clip'],kind=name,seed17=len(x),seed29=len(y),intersection=len(x&y),union=len(x|y),jaccard=len(x&y)/len(x|y) if x|y else np.nan))
 write(OUT/'error_overlap.csv',rows)


def visual_examples(plan):
 from PIL import Image,ImageDraw
 import html
 page=['<!doctype html><meta charset="utf-8"><h1>MSFCL群体支持诊断固定案例</h1><p>仅作示例，不是统计证明。按冻结清单、种子17、区域索引顺序选首个满足条件者。P3/P0操作点使用各视频GT扫描0.5% TN FPR，仅为诊断。参考是实际8个锚点；近邻帧不能视为独立证据。</p>'];selected=set();out=OUT/'preview';out.mkdir(exist_ok=True)
 anchors=[3*31+4,3*31+11,3*31+19,3*31+26,13*31+4,13*31+11,13*31+19,13*31+26]
 for item in plan['items']:
  if item['scope']=='TRAIN':continue
  r=item['row'];key=OUT/'probes'/f'17_{r["clip"]}_scores.npz'
  with np.load(key) as scores,np.load(OUT/'regions/17'/(r['clip']+'.npz')) as regions:
   y=scores['y'];
   if len(set(y))<2:continue
   a=operating(y,scores['P0'],.005)['threshold'];b=operating(y,scores['P3'],.005)['threshold'];old=scores['P0']>=a;new=scores['P3']>=b
   candidates=[('FN_relation_help',(y==1)&~old&new),('FN_still_missed',(y==1)&~new),('TN_suspected',(y==0)&new)]
   if r['source']=='traffic_4':candidates.append(('traffic_4_failure',(y==1)&~new))
   for kind,mask in candidates:
    if kind in selected or not mask.any():continue
    i=int(np.flatnonzero(mask)[0]);frame=int(scores['frame'][i]);cell=int(scores['cell'][i]);fi=int(np.flatnonzero(regions['frame']==frame)[0]);paths={int(t):p for t,p in r['frames']};target=Image.open(paths[frame]).convert('RGB');gtpath=r['targets'][str(frame)];gt=Image.open(gtpath).convert('RGB');canvas=Image.new('RGB',(1296,280),'white')
    with np.load(archived(item,17)) as raw:local=raw['local'][np.flatnonzero(raw['frame']==frame)[0]];prob=Image.fromarray((expit(local)*255).astype('uint8')).convert('RGB')
    for col,img in enumerate([target,gt,prob]):
     draw=ImageDraw.Draw(img)
     if col==0:
      for anchor in anchors:
       if anchor!=cell:draw.rectangle((anchor%31*14,anchor//31*14,anchor%31*14+13,anchor//31*14+13),outline='cyan',width=1)
     draw.rectangle((cell%31*14,cell//31*14,min(cell%31*14+13,431),min(cell//31*14+13,239)),outline='red',width=2);canvas.paste(img,(432*col,0))
    name=kind+'.png';canvas.save(out/name);page.extend(['<h2>'+kind+'</h2>','<p>'+html.escape(str(dict(source=r['source'],clip=r['clip'],frame=frame,cell=cell,probe={p:float(scores[p][i]) for p in ['P0','P1','P2','P3']},support={p:float(v) for p,v in zip(SUPPORT_NAMES,regions['support'][fi,cell])})))+'</p>','<p>左RGB含同帧参考；中GT；右LOCAL概率。</p><img width="1296" src="'+name+'">'])
    # Two chronologically adjacent context frames with actual anchors, never GT-selected.
    context=[int(t) for t,_ in r['frames']];at=context.index(frame)
    for other in [at-1,at+1]:
     if not 0<=other<len(context):continue
     image=Image.open(paths[context[other]]).convert('RGB');dr=ImageDraw.Draw(image)
     for anchor in anchors:dr.rectangle((anchor%31*14,anchor//31*14,anchor%31*14+13,anchor//31*14+13),outline='cyan',width=1)
     nm=f'{kind}_ref{context[other]}.png';image.save(out/nm);page.extend([f'<p>实际跨帧候选，原帧号{context[other]}</p>',f'<img src="{nm}">'])
    selected.add(kind)
 (out/'index.html').write_text('\n'.join(page)+ '<p>未出现的类别未强行构造：'+html.escape(str(set(['FN_relation_help','FN_still_missed','TN_suspected','traffic_4_failure'])-selected))+'</p>')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');args=p.parse_args()
 try:main('pilot' if args.pilot else 'run')
 except Exception as e:
  import traceback
  save(OUT/'failure.json',dict(error=repr(e),traceback=traceback.format_exc(),new_model_updates=0));raise
