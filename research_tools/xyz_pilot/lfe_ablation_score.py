"""Original LFE metrics and source-paired factorial contrasts; CPU only."""
from pathlib import Path
from collections import defaultdict
import time,json
import numpy as np
from scipy.ndimage import binary_erosion,binary_dilation
from PIL import Image
from . import lfe_fullframe_run as f
from . import lfe_fullframe_score as old
FULL=f.OUT;O=f.ROOT/'pvst_msfcl_lfe_component_ablation_v1';COLS=old.COLS

def path(root,arm,seed,split,clip,fixture=False):
 if arm=='FULL' and not fixture:return FULL/str(seed)/'predictions/FORENSIC'/split/f'{clip}.npz'
 return root/arm/str(seed)/'predictions'/split/f'{clip}.npz'
def packets(cfg,root,arm,seed,split):
 for row in cfg['sets'][split]:
  with np.load(path(root,arm,seed,split,row['clip'],cfg.get('fixture',False))) as a:
   ids=sorted(map(int,row['targets']));ix=[list(a['frame']).index(i) for i in ids];z=a['z'][ix];g=a['gt'][ix]
   assert z.shape==g.shape==(len(ids),240,432) and np.isfinite(z).all();assert all(np.array_equal(f.image(q['mask'],True,'cpu')[0].numpy(),gg) for q,gg in zip(f.target_rows(row),g));yield row,dict(z=z,gt=g,frame=np.array(ids))
def single_metrics(z,g,t):
 p=z>=t;tp=int((p&g).sum());fp=int((p&~g).sum());fn=int((~p&g).sum());tn=int((~p&~g).sum());return dict(TP=tp,FP=fp,FN=fn,TN=tn,IoU=tp/(tp+fp+fn) if g.any() else np.nan,Dice=2*tp/(2*tp+fp+fn) if g.any() else np.nan)
def independent_ap(z,g):
 if not g.any():return np.nan
 ids=np.argsort(-z.ravel(),kind='stable');v=z.ravel()[ids];ends=np.r_[np.flatnonzero(v[:-1]!=v[1:]),len(v)-1];tp=np.cumsum(g.ravel()[ids],dtype=np.int64)[ends];return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/g.sum())
def verify_full(base):
 begin=time.monotonic();cuts={(int(q['seed']),q['system']):float(q['threshold']) for q in f.csvrows(FULL/'thresholds.csv')};original=f.csvrows(FULL/'seed_macro.csv');result=[]
 for seed in [17,29]:
  assert f.sha(FULL/str(seed)/'encoder/epoch05.pt')==f.read(FULL/str(seed)/'frozen/identity.json')['encoder_sha'];rs=[]
  for split in ['old','expanded']:
   for row,q in packets(base,O,'FULL',seed,split):
    vals=[dict(AP=independent_ap(z,g),**single_metrics(z,g,cuts[seed,'FORENSIC'])) for z,g in zip(q['z'],q['gt'])];count={k:sum(v[k] for v in vals) for k in ['TP','FP','FN','TN']};tp,fp,fn,tn=[count[k] for k in ['TP','FP','FN','TN']];rs.append(dict(source=row['source'],clip=row['clip'],AP=float(np.nanmean([v['AP'] for v in vals])),IoU=float(np.nanmean([v['IoU'] for v in vals])),Dice=float(np.nanmean([v['Dice'] for v in vals])),FPR=fp/(fp+tn),recall=tp/(tp+fn),precision=tp/max(tp+fp,1),area=(tp+fp)/(tp+fp+fn+tn)))
  src=old.average(rs,['source'],COLS);now={k:float(np.mean([r[k] for r in src])) for k in COLS};ref=next(q for q in original if q['seed']==str(seed) and q['system']=='FORENSIC' and q['scope']=='combined');error=max(abs(now[k]-float(ref[k])) for k in COLS);assert error<1e-12;result.append(dict(seed=seed,max_metric_error=error,**now))
 f.write(O/'FULL_metric_verification.csv',result);return dict(seconds=time.monotonic()-begin,records=result,frames_per_seed=1324)
def contrast_rows(seed_source,stage):
 # Coefficients applied per seed/source before seed averaging. No AP contribution decomposition.
 contrasts={'FULL-DENSE_ONLY':dict(FULL=1,DENSE_ONLY=-1),'FULL-NO_READ':dict(FULL=1,NO_READ=-1),'NO_AUX-DENSE_ONLY':dict(NO_AUX=1,DENSE_ONLY=-1),'FULL-NO_AUX':dict(FULL=1,NO_AUX=-1),'NO_READ-DENSE_ONLY':dict(NO_READ=1,DENSE_ONLY=-1),'interaction':dict(FULL=1,NO_READ=-1,NO_AUX=-1,DENSE_ONLY=1)} if stage=='region' else {f'FULL-{a}':dict(FULL=1,**{a:-1}) for a in ['FREE_STEM','SINGLE_SCALE','NO_WINDOW']}
 index={(r['seed'],r['system'],r['scope'],r['source']):r for r in seed_source};out=[]
 for seed in [17,29]:
  for scope in ['old','expanded','combined']:
   names=sorted({r['source'] for r in seed_source if r['seed']==seed and r['scope']==scope})
   for contrast,weights in contrasts.items():
    for name in names:
     out.append(dict(seed=seed,scope=scope,source=name,contrast=contrast,primary=stage=='region' and contrast=='FULL-DENSE_ONLY',**{m:sum(w*float(index[seed,a,scope,name][m]) for a,w in weights.items()) for m in ['AP','IoU','FPR','recall','matched_recall']}))
 return out

def summarize(cfg,stage,fixture=False):
 start=time.monotonic();root=O/'smoke/pipeline' if fixture else O;dest=root/stage;dest.mkdir(parents=True,exist_ok=True);arms=['FULL']+cfg['stages'][stage];cuts=[];records=[];curves={};scan_cuts={};real=[];edges=[]
 previous=old.packets
 try:
  old.packets=lambda c,s,a,split:packets(c,root,a,s,split)
  for seed in [17,29]:
   for arm in arms:
    cut=f.old.ex.xy.metrics.calibrate(packets(cfg,root,arm,seed,'calibration'));opt=old.optimal_iou(cfg,seed,arm);cuts.append(dict(seed=seed,system=arm,**cut,IoU_opt_threshold=opt['threshold']))
    for split in ['old','expanded']:
     for row,q in packets(cfg,root,arm,seed,split):
      met,curve=f.old.ex.score(q['z'],q['gt'],cut['threshold']);op,_=f.old.ex.score(q['z'],q['gt'],opt['threshold']);curves[seed,arm,split,row['clip']]=curve
      levels,pp,nn=f.old.ex.xy.metrics.score_groups(q['z'],q['gt']);tp=np.r_[0,np.cumsum(pp)];fp=np.r_[0,np.cumsum(nn)];allow=np.searchsorted(fp,f.old.ex.xy.metrics.GRID*fp[-1],side='right')-1;ix=np.searchsorted(tp,tp[allow]);scan_cuts[seed,arm,split,row['clip']]=np.r_[np.nextafter(levels[0],np.float32(np.inf)),levels][ix];np.testing.assert_allclose(curve,np.stack([fp[ix]/fp[-1],tp[ix]/tp[-1]]),rtol=0,atol=0)
      records.append(dict(seed=seed,system=arm,scope=split,source=row['source'],clip=row['clip'],**met,**{'IoU_opt_'+k:op[k] for k in COLS}))
      if arm!='FULL':
       with np.load(path(root,'FULL',seed,split,row['clip'],fixture)) as ref:
        jx=[list(ref['frame']).index(i) for i in q['frame']];fullz=ref['z'][jx]
       ft=next(x['threshold'] for x in cuts if x['seed']==seed and x['system']=='FULL')
       for frame,z,g,zz in zip(q['frame'],q['z'],q['gt'],fullz):
        # Chebyshev-radius-3 erosion: image exterior is background; tiny objects keep empty interior.
        inner=binary_erosion(g,structure=np.ones((7,7),bool),border_value=0);band=g&~inner;outer=binary_dilation(g,structure=np.ones((7,7),bool),border_value=0)&~g;fullp=zz>=ft;p=z>=cut['threshold']
        for name,mask in [('inner_boundary3',band),('foreground_interior',inner),('outer_background3',outer)]:
         n=int(mask.sum());edges.append(dict(seed=seed,arm=arm,scope=split,source=row['source'],clip=row['clip'],frame=int(frame),area=name,pixels=n,FULL_positive=int((fullp&mask).sum()),ablation_positive=int((p&mask).sum()),FULL_recovered=int((fullp&~p&mask).sum()),FULL_lost=int((~fullp&p&mask).sum()),FULL_added_FP=int((fullp&~p&mask).sum()) if name=='outer_background3' else 0,FULL_removed_FP=int((~fullp&p&mask).sum()) if name=='outer_background3' else 0,tiny_object_without_interior=bool(g.any() and not inner.any())))
    realplan=cfg.get('fixture_real') or f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/real_plan.json')
    for clip in sorted({q['clip'] for q in realplan}):
     qs=[q for q in realplan if q['clip']==clip]
     if arm=='FULL' and not fixture:zs=[np.load(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/replay/full'/str(seed)/'real'/clip/f"{q['frame']:04}.npy") for q in qs]
     else:
      with np.load(path(root,arm,seed,'real',clip,fixture)) as a:zs=a['z'].copy();assert list(a['frame'])==[q['frame'] for q in qs]
     real.extend(dict(seed=seed,system=arm,source=q['source'],clip=clip,frame=q['frame'],FPR=float((z>=cut['threshold']).mean())) for q,z in zip(qs,zs))
    f.log('CPU SCORE',stage,seed,arm)
 finally:old.packets=previous
 f.write(dest/'thresholds.csv',cuts);f.write(dest/'clip_metrics.csv',records);cols=COLS+['IoU_opt_'+k for k in COLS];src=old.average(records,['seed','system','scope','source'],cols);src.extend([dict(r,scope='combined') for r in src]);matched=[];video_cuts=[]
 # Each ablation has its own FULL-paired operating point; do not reuse a different pair's recall.
 for arm in arms[1:]:
  for seed in [17,29]:
   for scope in ['old','expanded','combined']:
    names=sorted({r['source'] for r in src if r['seed']==seed and r['scope']==scope});cc={}
    for a in ['FULL',arm]:
     for n in names:cc[a,n]=np.mean([curves[seed,a,r['scope'],r['clip']] for r in records if r['seed']==seed and r['system']==a and r['source']==n and (scope=='combined' or r['scope']==scope)],axis=0)
    means={a:np.mean([cc[a,n] for n in names],axis=0) for a in ['FULL',arm]};cap=min(v[0,-1] for v in means.values());ix={a:int(np.searchsorted(v[0],cap+1e-12,'right')-1) for a,v in means.items()}
    for a in ['FULL',arm]:
     for rr in records:
      if rr['seed']==seed and rr['system']==a and (scope=='combined' or rr['scope']==scope):
       key=(seed,a,rr['scope'],rr['clip']);ii=ix[a];video_cuts.append(dict(seed=seed,comparison='FULL-'+arm,scope=scope,system=a,source=rr['source'],clip=rr['clip'],scan_budget=float(f.old.ex.xy.metrics.GRID[ii]),threshold=float(scan_cuts[key][ii]),actual_FPR=float(curves[key][0,ii]),recall=float(curves[key][1,ii])))
    for n in names:matched.append(dict(seed=seed,arm=arm,scope=scope,source=n,FULL_FPR=float(cc['FULL',n][0,ix['FULL']]),ablation_FPR=float(cc[arm,n][0,ix[arm]]),FULL_recall=float(cc['FULL',n][1,ix['FULL']]),ablation_recall=float(cc[arm,n][1,ix[arm]]),difference=float(cc['FULL',n][1,ix['FULL']]-cc[arm,n][1,ix[arm]]),FULL_scan_budget=float(f.old.ex.xy.metrics.GRID[ix['FULL']]),ablation_scan_budget=float(f.old.ex.xy.metrics.GRID[ix[arm]])))
 # Factorial recall uses a single common attainable operation point across all four conditions.
 for seed in [17,29]:
  for scope in ['old','expanded','combined']:
   names=sorted({r['source'] for r in src if r['seed']==seed and r['scope']==scope});cc={}
   for arm in arms:
    for n in names:cc[arm,n]=np.mean([curves[seed,arm,r['scope'],r['clip']] for r in records if r['seed']==seed and r['system']==arm and r['source']==n and (scope=='combined' or r['scope']==scope)],axis=0)
   means={arm:np.mean([cc[arm,n] for n in names],axis=0) for arm in arms};cap=min(v[0,-1] for v in means.values());ix={arm:int(np.searchsorted(v[0],cap+1e-12,'right')-1) for arm,v in means.items()}
   for r in src:
    if r['seed']==seed and r['scope']==scope:
     r['matched_recall']=float(cc[r['system'],r['source']][1,ix[r['system']]]);r['common_matched_FPR']=float(cc[r['system'],r['source']][0,ix[r['system']]]);r['common_scan_budget']=float(f.old.ex.xy.metrics.GRID[ix[r['system']]])
 f.write(dest/'factorial_operating_points.csv',[{k:q[k] for k in ['seed','system','scope','source','common_matched_FPR','matched_recall','common_scan_budget']} for q in src]);f.write(dest/'seed_source.csv',src);f.write(dest/'seed_macro.csv',old.average(src,['seed','system','scope'],cols+['matched_recall']));av=old.average(src,['system','scope','source'],cols+['matched_recall']);macro=old.average(av,['system','scope'],cols+['matched_recall']);f.write(dest/'macro.csv',macro);f.write(dest/'matched_sources.csv',matched);f.write(dest/'matched_video_thresholds.csv',video_cuts)
 contrasts=contrast_rows(src,stage);f.write(dest/'seed_source_contrasts.csv',contrasts);seed_contrasts=old.average(contrasts,['seed','scope','contrast'],['AP','IoU','FPR','recall','matched_recall']);f.write(dest/'seed_contrasts.csv',seed_contrasts);avc=old.average(contrasts,['scope','source','contrast'],['AP','IoU','FPR','recall','matched_recall']);summary=[];loo=[]
 for scope in ['old','expanded','combined']:
  for contrast in sorted({q['contrast'] for q in avc}):
   rr=[q for q in avc if q['scope']==scope and q['contrast']==contrast];names=[q['source'] for q in rr]
   for metric in ['IoU','AP','FPR','recall','matched_recall']:
    x=np.array([q[metric] for q in rr]);ci=np.percentile(np.random.default_rng(20261221).choice(x,(10000,len(x))).mean(1),[2.5,97.5]);other=[float(np.delete(x,i).mean()) if len(x)>1 else np.nan for i in range(len(x))];summary.append(dict(scope=scope,contrast=contrast,metric=metric,primary=stage=='region' and contrast=='FULL-DENSE_ONLY' and metric=='IoU',difference=float(x.mean()),CI_low=ci[0],CI_high=ci[1],up=int((x>0).sum()),tie=int((x==0).sum()),down=int((x<0).sum()),leave_one_out_min=float(np.nanmin(other)),leave_one_out_max=float(np.nanmax(other))));loo.extend(dict(scope=scope,contrast=contrast,metric=metric,excluded=n,difference=v) for n,v in zip(names,other))
 f.write(dest/'contrast_summary.csv',summary);f.write(dest/'leave_one_source_out.csv',loo);f.write(dest/'boundary_pixel_counts.csv',edges);f.write(dest/'real_frames.csv',real);rc=old.average(real,['seed','system','source','clip'],['FPR']);rs=old.average(rc,['seed','system','source'],['FPR']);f.write(dest/'real_sources.csv',rs);f.write(dest/'real_macro.csv',old.average(rs,['seed','system'],['FPR']))
 # Separate pooled pixels from source-macro recall in morphology strata.
 edge_summary=[]
 for seed in [17,29]:
  for arm in arms[1:]:
   for area in ['inner_boundary3','foreground_interior','outer_background3']:
    rr=[q for q in edges if q['seed']==seed and q['arm']==arm and q['area']==area];nn=sum(q['pixels'] for q in rr);ss=[]
    for n in sorted({q['source'] for q in rr}):
     pp=[q for q in rr if q['source']==n];den=sum(q['pixels'] for q in pp)
     if den:ss.append(dict(FULL_rate=sum(q['FULL_positive'] for q in pp)/den,ablation_rate=sum(q['ablation_positive'] for q in pp)/den))
    edge_summary.append(dict(seed=seed,arm=arm,area=area,pixels=nn,valid_sources=len(ss),FULL_positive=sum(q['FULL_positive'] for q in rr),ablation_positive=sum(q['ablation_positive'] for q in rr),FULL_recovered=sum(q['FULL_recovered'] for q in rr),FULL_lost=sum(q['FULL_lost'] for q in rr),FULL_source_macro_rate=float(np.mean([q['FULL_rate'] for q in ss])) if ss else np.nan,ablation_source_macro_rate=float(np.mean([q['ablation_rate'] for q in ss])) if ss else np.nan))
 f.write(dest/'boundary_summary.csv',edge_summary)
 lines=['# LFE核心模块消融 · '+stage,'','本轮核心问题：在固定全帧配方下识别模块的可重复定位贡献。','实际数据流：单帧RGB→残差编码/窗口→H与区域统计→像素定位；仅切换预定模块。','已执行结果：'+('仅训练样本接口短测，以下不是正式开发结论。' if fixture else '新条件均固定epoch5，FULL为原全帧独立头只读参照。'),'', '|系统|范围|AP|前景IoU|FPR|召回|Dice|','|---|---|---|---|---|---|---|']
 for q in macro:lines.append('|'+ '|'.join(str(q[k]) for k in ['system','scope','AP','IoU','FPR','recall','Dice'])+'|')
 lines+=['','主对比FULL−DENSE_ONLY的IoU；其余为探索性。区域效应不分摊LFE与视觉基线差距。','', '|对比|指标|差值|95%区间|来源升/平/降|','|---|---|---|---|---|']
 for q in summary:
  if q['scope']=='combined' and q['metric'] in ['IoU','AP']:lines.append(f"|{q['contrast']}|{q['metric']}|{q['difference']:+.6f}|[{q['CI_low']:+.6f},{q['CI_high']:+.6f}]|{q['up']}/{q['tie']}/{q['down']}|")
 lines+=['','|种子|对比|ΔIoU|ΔAP|Δ匹配召回|','|---|---|---|---|---|']
 for q in seed_contrasts:
  if q['scope']=='combined':lines.append(f"|{q['seed']}|{q['contrast']}|{q['IoU']:+.6f}|{q['AP']:+.6f}|{q['matched_recall']:+.6f}|")
 for seed in [17,29]:
  for arm in arms:
   rr=[q for q in rs if q['seed']==seed and q['system']==arm];worst=max(rr,key=lambda q:q['FPR']);wf=max([q for q in real if q['seed']==seed and q['system']==arm],key=lambda q:q['FPR']);lines.append(f"真片{arm}/{seed}宏FPR={np.mean([q['FPR'] for q in rr]):.8%}；最差来源{worst['source']}={worst['FPR']:.8%}；最差帧{wf['clip']}/{wf['frame']}={wf['FPR']:.8%}。")
 lines+=['','边界附表采用7×7方形结构元（Chebyshev半径3），画面外视为背景；内侧带=GT减侵蚀，内部=侵蚀，外侧邻近背景=膨胀减GT。空内部保留并单列，分母零记不可计算；恢复/新增漏检是FULL相对该重训条件的像素差，不是同一模型干预。','固定阈值来自460帧；IoU_opt单列。匹配FPR采用历史离散逐视频GT扫点、并列整组处理，不是部署阈值；实际FPR和扫描预算见matched_sources.csv。2×2的匹配召回使用四组共同操作点，避免把不同配对的点相加。','每种子差值、来源配对Bootstrap10000、逐一去来源、真片及边界计数见同目录CSV。训练失败与汇总失败分离；不自动追加训练。']
 if not fixture:
  monitors=[];cost=[]
  for arm in arms[1:]:
   for seed in [17,29]:
    folder=O/arm/str(seed)/'encoder';curve=f.csvrows(folder/'curve.csv');cost.append(dict(arm=arm,seed=seed,updates=len(curve),supervised=sum(int(q['frames']) for q in curve),update_seconds=sum(float(q['seconds']) for q in curve),peak_allocated_GiB=max(int(q['allocated']) for q in curve)/2**30,peak_reserved_GiB=max(int(q['reserved']) for q in curve)/2**30))
    for path0 in sorted((folder/'observations').glob('*/macro.csv')):
     monitors.extend(dict(arm=arm,seed=seed,step=int(path0.parent.name),**q) for q in f.csvrows(path0))
  f.write(dest/'monitor_macro.csv',monitors);f.write(dest/'training_cost.csv',cost);lines+=['','训练成本/峰值显存见training_cost.csv；注册/优化器/结构活跃参数见根parameters.csv，未用相同参数量或算力解释贡献。']
 (dest/'report.md').write_text('\n'.join(lines)+'\n');f.save(dest/'summary_complete.json',dict(status='COMPLETE',seconds=time.monotonic()-start,exit_code=0,fixture=fixture));return dict(report=str(dest/'report.md'),seconds=time.monotonic()-start)

def smoke_summary(cfg):
 # Genuine predictions from short-updated models on fixed training examples, never formal scores.
 fixture=f.read(O/'smoke/pipeline/fixture.json');mini=dict(cfg,fixture=True,sets=fixture['sets'],fixture_real=fixture['real']);return {stage:summarize(mini,stage,True) for stage in ['region','backbone']}
