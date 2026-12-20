"""Source-macro paired BASE_A_FULL/LFE_FULL scoring; no development fitting."""
from .visual_fullframe_run import O,L,f,xy,SEEDS
from . import lfe_fullframe_score as sc
from collections import defaultdict
from pathlib import Path
import numpy as np
COLS=sc.COLS
SYSTEMS=('BASE_A_FULL','LFE_FULL','HIST_BASE_A')
def path(seed,system,split,clip):
 if system=='BASE_A_FULL':return O/str(seed)/'predictions'/split/f'{clip}.npz'
 if system=='LFE_FULL':return L/str(seed)/'predictions/FORENSIC'/split/f'{clip}.npz'
 return f.PRIOR/'base_A'/split/f'{clip}.npz'
def packets(cfg,seed,system,split):
 for r in cfg['sets'][split]:
  with np.load(path(seed,system,split,r['clip'])) as a:
   q={k:a[k].copy() for k in ['z','gt','frame']};targets=f.target_rows(r);assert list(q['frame'])==[p['frame'] for p in targets]
   assert all(np.array_equal(g,xy.core.image(p['mask'],'L')>=128) for p,g in zip(targets,q['gt']))
   yield r,q
def summarize(cfg):
 oldpacket=sc.packets;sc.packets=packets;records=[];cuts=[];curves={};real=[];mon=[]
 try:
  for seed in SEEDS:
   for system in SYSTEMS:
    cut=f.old.ex.xy.metrics.calibrate(packets(cfg,seed,system,'calibration'));opt=sc.optimal_iou(cfg,seed,system);cuts.append(dict(seed=seed,system=system,**cut,IoU_opt_threshold=opt['threshold']))
    for split in ['old','expanded']:
     for r,q in packets(cfg,seed,system,split):
      main,curve=f.old.ex.score(q['z'],q['gt'],cut['threshold']);op,_=f.old.ex.score(q['z'],q['gt'],opt['threshold']);curves[seed,system,split,r['clip']]=curve;records.append(dict(seed=seed,system=system,scope=split,source=r['source'],clip=r['clip'],**main,**{'IoU_opt_'+k:op[k] for k in COLS}))
    f.log('SCORE',seed,system)
   # True-original pixel FPR: no AP for all-negative frames, frozen cutoff.
   plan=f.read(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/real_plan.json')
   for system in ['BASE_A_FULL','LFE_FULL']:
    cutoff=next(q['threshold'] for q in cuts if q['seed']==seed and q['system']==system)
    for clip in sorted({q['clip'] for q in plan}):
     qs=[q for q in plan if q['clip']==clip]
     if system=='BASE_A_FULL':
      with np.load(O/str(seed)/'predictions/real'/f'{clip}.npz') as a:assert list(a['frame'])==[q['frame'] for q in qs];zs=a['z']
     else:zs=[np.load(f.ROOT/'pvst_msfcl_lfe_fullframe_audit_v1/replay/full'/str(seed)/'real'/clip/f"{q['frame']:04}.npy") for q in qs]
     for q,z in zip(qs,zs):real.append(dict(seed=seed,system=system,source=q['source'],clip=clip,frame=q['frame'],FPR=float((z>=cutoff).mean())))
 finally:sc.packets=oldpacket
 f.write(O/'thresholds.csv',cuts);f.write(O/'clip_metrics.csv',records);cols=COLS+['IoU_opt_'+k for k in COLS];src=sc.average(records,['seed','system','scope','source'],cols);src.extend(dict(q,scope='combined') for q in list(src));f.write(O/'seed_source.csv',src);macro=sc.average(src,['seed','system','scope'],cols);f.write(O/'seed_macro.csv',macro);avg=sc.average(src,['system','scope','source'],cols);f.write(O/'source.csv',avg);f.write(O/'macro.csv',sc.average(avg,['system','scope'],cols));f.write(O/'real_frames.csv',real);rc=sc.average(real,['seed','system','source','clip'],['FPR']);rs=sc.average(rc,['seed','system','source'],['FPR']);f.write(O/'real_sources.csv',rs);f.write(O/'real_macro.csv',sc.average(rs,['seed','system'],['FPR']))
 # Independently match the discrete attainable FPR grid for every pair and seed.
 matched=[]
 for seed in SEEDS:
  for scope in ['old','expanded','combined']:
   names=sorted({r['source'] for r in records if r['seed']==seed and (scope=='combined' or r['scope']==scope)});cc={}
   for sys in ['BASE_A_FULL','LFE_FULL']:
    for name in names:cc[sys,name]=np.mean([curves[seed,sys,r['scope'],r['clip']] for r in records if r['seed']==seed and r['system']==sys and r['source']==name and (scope=='combined' or r['scope']==scope)],axis=0)
   means={s:np.mean([cc[s,n] for n in names],axis=0) for s in ['BASE_A_FULL','LFE_FULL']};cap=min(v[0,-1] for v in means.values());ix={s:int(np.searchsorted(v[0],cap+1e-12,'right')-1) for s,v in means.items()}
   for n in names:matched.append(dict(seed=seed,scope=scope,source=n,BASE_A_FPR=float(cc['BASE_A_FULL',n][0,ix['BASE_A_FULL']]),LFE_FPR=float(cc['LFE_FULL',n][0,ix['LFE_FULL']]),BASE_A_recall=float(cc['BASE_A_FULL',n][1,ix['BASE_A_FULL']]),LFE_recall=float(cc['LFE_FULL',n][1,ix['LFE_FULL']]),recall_difference=float(cc['LFE_FULL',n][1,ix['LFE_FULL']]-cc['BASE_A_FULL',n][1,ix['BASE_A_FULL']])))
 f.write(O/'matched_sources.csv',matched);f.write(O/'matched_macro.csv',sc.average(matched,['seed','scope'],['BASE_A_FPR','LFE_FPR','BASE_A_recall','LFE_recall','recall_difference']))
 pairs=[];ds=[]
 for scope in ['old','expanded','combined']:
  aa={q['source']:q for q in avg if q['system']=='BASE_A_FULL' and q['scope']==scope};bb={q['source']:q for q in avg if q['system']=='LFE_FULL' and q['scope']==scope};names=sorted(aa)
  for metric in ['AP','IoU']:
   x=np.array([bb[n][metric]-aa[n][metric] for n in names]);ci=np.percentile(np.random.default_rng(20261221).choice(x,(10000,len(x))).mean(1),[2.5,97.5]);j=int(np.argmax(abs(x)));pairs.append(dict(scope=scope,metric=metric,LFE_minus_A=float(x.mean()),up=int((x>0).sum()),tie=int((x==0).sum()),down=int((x<0).sum()),CI_low=ci[0],CI_high=ci[1],most_influential=names[j],without_influential=float(np.delete(x,j).mean())));ds.extend(dict(scope=scope,source=n,metric=metric,difference=float(v)) for n,v in zip(names,x))

 for scope in ['old','expanded','combined']:
  mm=sc.average([q for q in matched if q['scope']==scope],['source'],['recall_difference']);names=[q['source'] for q in mm];x=np.array([q['recall_difference'] for q in mm]);ci=np.percentile(np.random.default_rng(20261221).choice(x,(10000,len(x))).mean(1),[2.5,97.5]);j=int(np.argmax(abs(x)));pairs.append(dict(scope=scope,metric='matched_recall',LFE_minus_A=float(x.mean()),up=int((x>0).sum()),tie=int((x==0).sum()),down=int((x<0).sum()),CI_low=ci[0],CI_high=ci[1],most_influential=names[j],without_influential=float(np.delete(x,j).mean())));ds.extend(dict(scope=scope,source=n,metric='matched_recall',difference=float(v)) for n,v in zip(names,x))
 f.write(O/'paired_differences.csv',ds);f.write(O/'paired_summary.csv',pairs)
 # Epoch curves: eval cut0, fixed training/calibration sets, source-equal.
 for seed in SEEDS:
  folder=O/str(seed)/'model/observations'
  for p in sorted(folder.glob('*/frames.csv')):
   rr=f.csvrows(p);a=sc.average(rr,['group','source','clip'],COLS);a=sc.average(a,['group','source'],COLS);a=sc.average(a,['group'],COLS);mon.extend(dict(seed=seed,step=int(p.parent.name),**q) for q in a)
 f.write(O/'monitor_macro.csv',mon)
 # Fixed original first lexical, D09, new first lexical, full RGB and error overlays.
 from PIL import Image
 html=['<meta charset="utf-8"><h1>预先固定同帧对照</h1>']
 for split in ['old','expanded']:
  choices=[sorted(cfg['sets'][split],key=lambda r:r['clip'])[0]]
  if split=='old':choices.append(next(r for r in cfg['sets'][split] if r['source']=='D09'))
  for r in choices:
   q=f.target_rows(r)[0];rgb=xy.core.image(q['rgb'],'RGB');g=xy.core.image(q['mask'],'L')>=128
   for seed in SEEDS:
    panels=[rgb,np.repeat(g[...,None],3,2).astype('uint8')*255]
    for sys in ['BASE_A_FULL','LFE_FULL']:
     with np.load(path(seed,sys,split,r['clip'])) as a:z=a['z'][0]
     cut=next(x['threshold'] for x in cuts if x['seed']==seed and x['system']==sys);b=z>=cut;overlay=rgb.copy();overlay[b&~g]=[255,0,0];overlay[~b&g]=[0,60,255];panels.extend([np.repeat(b[...,None],3,2).astype('uint8')*255,overlay])
    fn=f'preview_{seed}_{r["clip"]}.jpg';Image.fromarray(np.hstack(panels)).save(O/fn);html.append(f'<p>{seed} {r["clip"]}/{q["frame"]}: RGB/GT/A/A FP-FN/LFE/LFE FP-FN</p><img width="100%" src="{fn}">')
 (O/'preview.html').write_text(''.join(html))
 lines=['# DiffuEraser 同监督预算全帧视觉对照','', '本轮核心问题：同训练来源、全帧批次与监督更新下，项目BASE_A与独立LFE的系统差距。','', '实际工作流：BASE_A_FULL使用冻结R0 DINO/LoRA→联合点→XY块→同帧关系→像素MLP，LFE读取自身已完成epoch5；非官方Spatial复现。','', '实际执行结果：每视觉初值固定5轮12125步96970监督呈现；以第5轮为主，不选开发最佳。预训练/精度/损失与计算量未配平。','', '|seed|系统|范围|AP|前景IoU|FPR|召回|精确率|Dice|','|---|---|---|---|---|---|---|---|---|']
 for q in macro:lines.append('|'+ '|'.join(str(q[k]) for k in ['seed','system','scope','AP','IoU','FPR','recall','precision','Dice'])+'|')
 lines+=['','主差值LFE_FULL−BASE_A_FULL；paired_summary.csv为来源配对Bootstrap，先来源内平均种子再来源等权。matched_macro.csv依赖开发GT扫描，仅是排序诊断。真片无正类AP，见real_macro.csv及逐帧表。','', '训练/定阈曲线见monitor_macro.csv；各轮完整定阈集用于过拟合观察，第5轮与事后最高轮的差异不得回写原主结果。开发经历多轮研究，不是最终测试。','', '若增量小或不稳定如实保留，不自动加训练。参数与资源、初值和额外预训练参见delivery_report.md、protocol.json、runtime.json、curve.csv。']

 for seed in SEEDS:
  for system in ['BASE_A_FULL','LFE_FULL']:
   ss=[q for q in rs if q['seed']==seed and q['system']==system];worst=max(ss,key=lambda q:q['FPR']);worst_frame=max([q for q in real if q['seed']==seed and q['system']==system],key=lambda q:q['FPR']);lines.append(f"真片 {seed}/{system}: 宏FPR={np.mean([q['FPR'] for q in ss]):.8%}，最差来源{worst['source']}={worst['FPR']:.8%}；最差帧{worst_frame['clip']}/{worst_frame['frame']}={worst_frame['FPR']:.8%}。")
 for seed in SEEDS:
  rr=[q for q in mon if q['seed']==seed and q['group']=='cal460'];best=max(rr,key=lambda q:(q['AP'],-q['step'])) if rr else None
  if best:
   last=next(q for q in rr if q['step']==12125);lines.append(f"W{seed} 完整460帧最高AP在步{best['step']}；末轮减最高={last['AP']-best['AP']:+.6f}，仅事后观察，不改变固定末轮。")
 if mon:
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,ax=plt.subplots()
  for seed in SEEDS:
   for group in ['train64','cal64','cal460']:
    qq=sorted([q for q in mon if q['seed']==seed and q['group']==group],key=lambda q:q['step']);ax.plot([q['step'] for q in qq],[q['AP'] for q in qq],marker='.',label=f'{seed} {group}')
  ax.legend(fontsize=7);ax.set_xlabel('Update');ax.set_ylabel('Source macro AP');ax.grid(alpha=.3);fig.tight_layout();fig.savefig(O/'training_curves.png',dpi=140);plt.close(fig);lines.append('![固定观察曲线](training_curves.png)')
 for seed in SEEDS:
  curve=f.csvrows(O/str(seed)/'model/curve.csv');lines.append(f"W{seed} 更新热步合计{sum(float(q['seconds']) for q in curve):.1f}s；峰值allocated={max(int(q['allocated']) for q in curve)/2**30:.3f}GiB，reserved={max(int(q['reserved']) for q in curve)/2**30:.3f}GiB；监控/保存/汇总另计。")
 (O/'report.md').write_text('\n'.join(lines)+'\n');f.save(O/'summary_complete.json',dict(status='COMPLETE',exit_code=0))
