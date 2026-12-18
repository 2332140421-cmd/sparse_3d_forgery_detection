"""CPU-only final scoring for LFE full-frame training and original-budget fusion."""
import csv,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from . import lfe_fullframe_run as r
SYSTEMS=['BASE_A','A_ONLY','FORENSIC','A_FORENSIC','HIST_FUSION','STABILITY_FORENSIC']
COLS=['AP','IoU','Dice','FPR','recall','precision','area']
def average(rows,keys,cols):
 d=defaultdict(list)
 for q in rows:d[tuple(q[k] for k in keys)].append(q)
 return [dict(zip(keys,k),**{c:float(np.nanmean([float(q[c]) for q in v])) for c in cols}) for k,v in d.items()]
def path(s,a,split,clip):
 if a=='HIST_FUSION':return r.PRIOR/str(s)/'predictions/A_FORENSIC'/split/f'{clip}.npz'
 if a=='STABILITY_FORENSIC':return r.STABLE/f'W{s}/predictions'/split/f'{clip}.npz'
 return r.OUT/str(s)/'predictions'/a/split/f'{clip}.npz'
def packets(cfg,s,a,split):
 for row in cfg['sets'][split]:
  with np.load(path(s,a,split,row['clip'])) as f:yield row,{k:f[k].copy() for k in ['z','gt','frame']}
def groups(z,g):
 o=np.argsort(-z.ravel(),kind='stable');v=z.ravel()[o];gt=g.ravel()[o];ends=np.r_[np.flatnonzero(v[1:]!=v[:-1]),len(v)-1];tp=np.cumsum(gt,dtype=np.int64)[ends];fp=ends+1-tp
 return v[ends],tp,fp
def optimal_iou(cfg,s,a):
 counts=CounterSources(cfg['sets']['calibration']);vs=[];deltas=[]
 for row,q in packets(cfg,s,a,'calibration'):
  pos=int(q['gt'].any((1,2)).sum())
  if not pos:continue
  weight=1/len(counts)/counts[row['source']]/pos
  for z,g in zip(q['z'],q['gt']):
   if not g.any():continue
   v,tp,fp=groups(z,g);iou=tp/(g.sum()+fp);vs.append(v);deltas.append(np.diff(np.r_[0.,iou])*weight)
 v=np.concatenate(vs);d=np.concatenate(deltas);o=np.argsort(-v,kind='stable');v=v[o];ends=np.r_[np.flatnonzero(v[1:]!=v[:-1]),len(v)-1];curve=np.cumsum(d[o],dtype=np.float64)[ends];best=int(np.argmax(curve))
 return dict(threshold=float(v[ends[best]]),calibration_IoU=float(curve[best]),rule='source-equal foreground IoU; exact grouped ties; calibration only')
def CounterSources(rows):
 d=defaultdict(int)
 for q in rows:d[q['source']]+=1
 return d

def summarize(cfg):
 begin=time.monotonic();O=r.OUT
 assert all((O/str(s)/'A_FORENSIC/complete.json').exists() for s in [17,29]), 'finish paired readouts first'
 rows=[];cuts=[];curves={};transitions=[]
 original={(q['seed'],q['arm']):float(q['threshold']) for q in r.csvrows(r.PRIOR/'thresholds.csv')}
 for s in [17,29]:
  for a in SYSTEMS:
   cut=r.old.ex.xy.metrics.calibrate(packets(cfg,s,a,'calibration'))
   if a in ['BASE_A','A_ONLY']:assert cut['threshold']==original[str(s),a]
   cache=O/'iou_opt'/f'{s}_{a}.json'
   if cache.exists():opt=r.read(cache)
   else:opt=optimal_iou(cfg,s,a);r.save(cache,opt)
   cuts.append(dict(seed=s,system=a,**cut,IoU_opt_threshold=opt['threshold'],IoU_opt_calibration=opt['calibration_IoU']))
   for split in ['old','expanded']:
    for row,q in packets(cfg,s,a,split):
     with np.load(path(s,'BASE_A',split,row['clip'])) as base:assert np.array_equal(base['gt'],q['gt']) and np.array_equal(base['frame'],q['frame'])
     met,curve=r.old.ex.score(q['z'],q['gt'],cut['threshold']);op,_=r.old.ex.score(q['z'],q['gt'],opt['threshold']);curves[s,a,split,row['clip']]=curve
     rows.append(dict(seed=s,system=a,scope=split,source=row['source'],clip=row['clip'],**met,**{'IoU_opt_'+k:op[k] for k in COLS}))
   r.log('CPU SCORE',s,a)
 r.write(O/'thresholds.csv',cuts);r.write(O/'clip_metrics.csv',rows)
 cols=COLS+['IoU_opt_'+k for k in COLS]
 source=average(rows,['seed','system','scope','source'],cols);source.extend([dict(q,scope='combined') for q in source]);r.write(O/'seed_source.csv',source)
 macro=average(source,['seed','system','scope'],cols);avgsource=average(source,['system','scope','source'],cols);avgmacro=average(avgsource,['system','scope'],cols)
 r.write(O/'seed_macro.csv',macro);r.write(O/'source.csv',avgsource);r.write(O/'macro.csv',avgmacro)
 # Each comparison re-aligns the actual available FPR from the same original GT-scan grid.
 matches=[]
 contrasts=[('A_FORENSIC','A_ONLY'),('A_FORENSIC','BASE_A'),('A_FORENSIC','HIST_FUSION'),('FORENSIC','STABILITY_FORENSIC')]
 for left,right in contrasts:
  for s in [17,29]:
   for scope in ['old','expanded','combined']:
    names=sorted({q['source'] for q in rows if scope=='combined' or q['scope']==scope});sc={}
    for a in [left,right]:
     for n in names:sc[a,n]=np.mean([curves[s,a,q['scope'],q['clip']] for q in rows if q['seed']==s and q['system']==a and q['source']==n and (scope=='combined' or q['scope']==scope)],axis=0)
    means={a:np.mean([sc[a,n] for n in names],axis=0) for a in [left,right]};cap=min(means[a][0,-1] for a in [left,right]);ix={a:np.searchsorted(means[a][0],cap+1e-12,'right')-1 for a in [left,right]}
    for n in names:matches.append(dict(seed=s,scope=scope,source=n,contrast=left+'-'+right,left_FPR=float(sc[left,n][0,ix[left]]),right_FPR=float(sc[right,n][0,ix[right]]),left_recall=float(sc[left,n][1,ix[left]]),right_recall=float(sc[right,n][1,ix[right]])))
 r.write(O/'matched_source.csv',matches);r.write(O/'matched_macro.csv',average(matches,['seed','scope','contrast'],['left_FPR','right_FPR','left_recall','right_recall']))
 # Common frozen BASE_A decisions; neither A nor its threshold is refitted on development.
 C={(q['seed'],q['system']):q['threshold'] for q in cuts}
 for s in [17,29]:
  for split in ['old','expanded']:
   for row,a in packets(cfg,s,'BASE_A',split):
    with np.load(path(s,'A_FORENSIC',split,row['clip'])) as f,np.load(path(s,'A_ONLY',split,row['clip'])) as only:
     g=a['gt'];b=a['z']>=C[s,'BASE_A'];p=f['z']>=C[s,'A_FORENSIC'];assert np.array_equal(b,only['z']>=C[s,'A_ONLY'])
     transitions.append(dict(seed=s,scope=split,source=row['source'],clip=row['clip'],GT=int(g.sum()),background=int((~g).sum()),A_FN=int((g&~b).sum()),A_TP=int((g&b).sum()),A_TN=int((~g&~b).sum()),A_FP=int((~g&b).sum()),recovered=int((g&~b&p).sum()),lost=int((g&b&~p).sum()),new_FP=int((~g&~b&p).sum()),removed_FP=int((~g&b&~p).sum())))
 r.write(O/'pixel_transitions.csv',transitions)
 countcols=[k for k in transitions[0] if k not in ['seed','scope','source','clip']];sourcepixels=[];pooled=[]
 for s in [17,29]:
  for name in sorted({q['source'] for q in transitions}):
   rr=[q for q in transitions if q['seed']==s and q['source']==name];c={k:sum(q[k] for q in rr) for k in countcols}
   sourcepixels.append(dict(seed=s,source=name,**c,net=c['recovered']-c['lost'],net_FP=c['new_FP']-c['removed_FP'],recovery=c['recovered']/c['A_FN'] if c['A_FN'] else np.nan,destruction=c['lost']/c['A_TP'] if c['A_TP'] else np.nan,TN_new_FP=c['new_FP']/c['A_TN'] if c['A_TN'] else np.nan))
  for group in ['D09','other15','all16']:
   rr=[q for q in sourcepixels if q['seed']==s and (group=='all16' or (q['source']=='D09')==(group=='D09'))];c={k:sum(q[k] for q in rr) for k in countcols}
   pooled.append(dict(seed=s,group=group,sources=len(rr),**c,net=c['recovered']-c['lost'],net_FP=c['new_FP']-c['removed_FP'],recovery=c['recovered']/c['A_FN'] if c['A_FN'] else np.nan,macro_recovery=float(np.nanmean([q['recovery'] for q in rr]))))
 r.write(O/'pixel_sources.csv',sourcepixels);r.write(O/'pixel_pooled.csv',pooled)
 # Source-level AP gain averaged across seeds first, then sources, not 2N independent videos.
 paired=[];diffs=[]
 for scope in ['old','expanded','combined']:
  a={q['source']:q for q in avgsource if q['scope']==scope and q['system']=='A_FORENSIC'};b={q['source']:q for q in avgsource if q['scope']==scope and q['system']=='A_ONLY'};names=sorted(a);x=np.array([a[n]['AP']-b[n]['AP'] for n in names]);ci=np.percentile(np.random.default_rng(20261218).choice(x,(10000,len(x))).mean(1),[2.5,97.5]);largest=int(np.argmax(x));paired.append(dict(scope=scope,AP_gain=float(x.mean()),up=int((x>0).sum()),tie=int((x==0).sum()),down=int((x<0).sum()),CI_low=ci[0],CI_high=ci[1],largest_source=names[largest],without_largest=float(np.delete(x,largest).mean())))
  diffs.extend(dict(scope=scope,source=n,AP_difference=a[n]['AP']-b[n]['AP']) for n in names)
 r.write(O/'paired_AP.csv',paired);r.write(O/'source_AP_differences.csv',diffs)
 # Frozen samples: first lexical original clip, D09, first lexical expanded clip, first target.
 preview=[]
 for split,choices in [('old',[sorted(cfg['sets']['old'],key=lambda x:x['clip'])[0],next(q for q in cfg['sets']['old'] if q['source']=='D09')]),('expanded',[sorted(cfg['sets']['expanded'],key=lambda x:x['clip'])[0]])]:
  for row in choices:
   q=r.target_rows(row)[0]
   for s in [17,29]:
    panels=[np.array(Image.open(q['rgb']).convert('RGB')),np.repeat((np.array(Image.open(q['mask']).convert('L'))>=128)[...,None],3,2).astype('uint8')*255]
    for a in ['BASE_A','FORENSIC','A_FORENSIC']:
     with np.load(path(s,a,split,row['clip'])) as f:panels.append(np.repeat((f['z'][0]>=C[s,a])[...,None],3,2).astype('uint8')*255)
    name=f"preview_{s}_{row['clip']}.png";Image.fromarray(np.hstack(panels)).save(O/name);preview.append(f'<p>W{s} {row["clip"]} frame {q["frame"]}: RGB / GT / BASE_A / LFE / fusion</p><img width="1200" src="{name}">')
 (O/'preview.html').write_text('<meta charset="utf-8">'+''.join(preview))
 training_report(cfg,source,macro,paired,pooled)
 r.save(O/'summary_execution.json',dict(seconds=time.monotonic()-begin,exit_code=0,additional_forward=0));r.save(O/'complete.json',dict(status='COMPLETE',encoder_updates=cfg['updates'],encoder_supervised=cfg['supervised'],readout_updates=735,seeds=[17,29]))

def training_report(cfg,source,macro,paired,pixels):
 O=r.OUT;monitor=[];cost=[]
 for s in [17,29]:
  folder=O/str(s)/'encoder';curve=r.csvrows(folder/'curve.csv');assert len(curve)==cfg['updates'];obs=[]
  for p in sorted((folder/'observations').glob('*/frames.csv')):
   rr=r.csvrows(p);cs=average(rr,['step','group','source','clip'],COLS+['seen','loss']);ss=average(cs,['step','group','source'],COLS+['seen','loss']);mm=average(ss,['step','group'],COLS+['seen','loss']);monitor.extend(dict(seed=s,**q) for q in mm);obs.extend(ss)
  r.write(folder/'monitor_source.csv',obs)
  readout_curve=r.csvrows(O/str(s)/'A_FORENSIC/curve.csv');assert len(readout_curve)==735
  replay=sum(json.loads(line)['replayed_updates'] for line in (folder/'resume_events.jsonl').read_text().splitlines()) if (folder/'resume_events.jsonl').exists() else 0
  cost.append(dict(seed=s,uncheckpointed_updates_replayed=replay,readout_updates=len(readout_curve),readout_seconds=sum(float(q['seconds']) for q in readout_curve),encoder_updates=len(curve),encoder_frames=sum(int(q['frames']) for q in curve),encoder_seconds=sum(float(q['seconds']) for q in curve),allocated=max(int(q['allocated']) for q in curve),reserved=max(int(q['reserved']) for q in curve)))
 r.write(O/'monitor_macro.csv',monitor);r.write(O/'run_cost.csv',cost)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(15,4))
 for ax,g in zip(axes,['train64','cal_small','cal_full']):
  for s in [17,29]:
   rs=sorted([q for q in monitor if q['seed']==s and q['group']==g],key=lambda q:int(q['step']));ax.plot([int(q['step']) for q in rs],[q['AP'] for q in rs],marker='.',label=f'W{s}')
  ax.set_title(g);ax.set_xlabel('updates');ax.set_ylabel('source macro AP');ax.legend();ax.grid(alpha=.3)
 fig.tight_layout();fig.savefig(O/'training_AP.png',dpi=140);plt.close(fig)
 def tab(h,rs):return '\n'.join(['|'+'|'.join(h)+'|','|'+'|'.join(['---']*len(h))+'|']+['|'+'|'.join(map(str,q))+'|' for q in rs])
 txt=['# LFE稳定性实验二：全帧训练与冻结互补定位','**核心改动** 全合法帧无放回、跨来源混合有效batch8、固定5轮，检验整体训练协议，不分解各项改动贡献。','**实际工作流** 独立RGB LFE → 冻结epoch5 → 原BASE_A及原预算融合读出；没有DINO直通LFE，没有新MSFCL。','**限制** 仅两份初值、经过选型的开发来源；新读出种子初值不同，融合差异不全是编码器贡献。不以开发选轮，未评价真片FPR。','## 独立头',tab(['seed','范围','系统','AP','固定前景IoU','固定FPR','召回','精确率','Dice'],[[q['seed'],q['scope'],q['system']]+[f'{q[k]:.5f}' for k in ['AP','IoU','FPR','recall','precision','Dice']] for q in macro if q['system'] in ['FORENSIC','STABILITY_FORENSIC']]),'## 冻结融合',tab(['seed','范围','系统','AP','前景IoU','固定FPR','召回'],[[q['seed'],q['scope'],q['system']]+[f'{q[k]:.5f}' for k in ['AP','IoU','FPR','recall']] for q in macro if q['system'] in ['BASE_A','A_ONLY','A_FORENSIC','HIST_FUSION']]),'## 融合−仅A（先来源内平均种子）',tab(['范围','AP增量','升/平/降','来源CI','去最大来源'],[[q['scope'],f"{q['AP_gain']:+.5f}",f"{q['up']}/{q['tie']}/{q['down']}",f"[{q['CI_low']:+.5f},{q['CI_high']:+.5f}]",f"{q['largest_source']}: {q['without_largest']:+.5f}"] for q in paired]),'## 同一BASE_A决策的像素变化',tab(['seed','范围','补回','破坏','净检出','恢复率','新增/消除FP'],[[q['seed'],q['group'],q['recovered'],q['lost'],q['net'],f"{q['recovery']:.4%}",f"{q['new_FP']}/{q['removed_FP']}"] for q in pixels]),'像素合计与来源宏恢复率分开见pixel_pooled.csv；每个种子独立计数，不把重复观察合并成更多独立像素。','460帧按0.5%全局背景FPR选部署阈值；IoU最优全局阈值只由同一确定集选择，迁移结果为IoU_opt_*列，不替代主表。原正GT帧→视频→来源归约，空GT不入AP/前景IoU；合法空GT训练帧仍保留。','相近实际FPR重新按每个比较配对，见matched_macro.csv及matched_source.csv；它依赖GT扫描，仅为排序诊断，历史操作点不直接相减。','## 训练与结论']
 for s in [17,29]:
  cur=next(q for q in macro if q['seed']==s and q['scope']=='combined' and q['system']=='FORENSIC');ref=next(q for q in macro if q['seed']==s and q['scope']=='combined' and q['system']=='STABILITY_FORENSIC');txt.append(f"W{s}独立AP={cur['AP']:.5f}，较稳定性一{cur['AP']-ref['AP']:+.5f}；固定IoU差{cur['IoU']-ref['IoU']:+.5f}。")
  pp=next(q for q in pixels if q['seed']==s and q['group']=='all16');txt.append(f"W{s}融合相对A净检出{pp['net']:+d}、净背景误报{pp['net_FP']:+d}。这是各自确定集阈值迁移后的行为，另结合排序指标解释。")
  a=next(q for q in monitor if q['seed']==s and q['group']=='cal_full' and int(q['step'])==cfg['updates_per_epoch']*4);b=next(q for q in monitor if q['seed']==s and q['group']=='cal_full' and int(q['step'])==cfg['updates']);delta=b['AP']-a['AP'];txt.append(f"W{s}完整确定集第4→5轮AP变化{delta:+.5f}（{'上升' if delta>0 else '下降' if delta<0 else '不变'}；不追加训练）。")
 aps={s:next(q['AP'] for q in macro if q['seed']==s and q['system']=='FORENSIC' and q['scope']=='combined') for s in [17,29]};txt.append(f"两初值绝对AP差={abs(aps[17]-aps[29]):.5f}；弱组绝对AP={min(aps.values()):.5f}。须同时检查强组是否退化，不把差距缩小自动称为稳定。")
 txt+=['实际更新/计时/显存见run_cost.csv；两条只代表当前初值，不证明所有种子稳定。所有收益只归于整体全帧训练协议；没有证明生成器指纹、物理因果或跨内容机制兼容性。','原始float预测、帧键、GT、阈值、逐来源、固定预览和训练曲线均保留。报告生成后不自动追加实验。']
 cuts={(int(q['seed']),q['system']):q for q in r.csvrows(O/'thresholds.csv')}
 txt+=['## 确定集IoU最优阈值迁移（辅助）',tab(['seed','系统','阈值','IoU','FPR','召回','精确率'],[[q['seed'],q['system'],f"{float(cuts[q['seed'],q['system']]['IoU_opt_threshold']):.6f}"]+[f"{q['IoU_opt_'+k]:.5f}" for k in ['IoU','FPR','recall','precision']] for q in macro if q['scope']=='combined' and q['system'] in ['FORENSIC','A_FORENSIC']]),'## 来源内先平均两初值的合并指标']
 seedavg=average(source,['system','scope','source'],COLS);seedavg=average(seedavg,['system','scope'],COLS)
 txt.append(tab(['系统','AP','IoU','FPR','召回'],[[q['system']]+[f"{q[k]:.5f}" for k in ['AP','IoU','FPR','recall']] for q in seedavg if q['scope']=='combined']))
 match=r.csvrows(O/'matched_macro.csv');txt+=['## 融合−仅A的相近实际FPR',tab(['seed','融合实际FPR','仅A实际FPR','融合召回','仅A召回'],[[q['seed']]+[f"{float(q[k]):.4%}" for k in ['left_FPR','right_FPR','left_recall','right_recall']] for q in match if q['scope']=='combined' and q['contrast']=='A_FORENSIC-A_ONLY'])]
 both=all(q['net']>0 for q in pixels if q['group']=='all16');txt.insert(3,'**主要结果** 两初值融合是否均净补检：'+('是' if both else '否')+'；实际补回、破坏及背景误报变化必须一起看，见主表。')
 gains={s:next(q['AP'] for q in macro if q['seed']==s and q['system']=='FORENSIC' and q['scope']=='combined')-next(q['AP'] for q in macro if q['seed']==s and q['system']=='STABILITY_FORENSIC' and q['scope']=='combined') for s in [17,29]}
 txt.append('强初值W17是否退化：'+('是' if gains[17]<0 else '否')+'；差距缩小不能代替两组绝对能力改善。')
 txt.append('## 实际计算成本\n'+tab(['seed','编码器更新/帧','更新计时','读出更新/计时','训练更新峰值allocated/reserved GiB','恢复重放更新'],[[q['seed'],f"{q['encoder_updates']}/{q['encoder_frames']}",f"{q['encoder_seconds']:.2f}s",f"{q['readout_updates']}/{q['readout_seconds']:.2f}s",f"{q['allocated']/2**30:.3f}/{q['reserved']/2**30:.3f}",q['uncheckpointed_updates_replayed']] for q in cost]))
 txt.append('编码器每初值'+str(cfg['epochs'])+'轮，合法训练帧每轮一次；冻结阶段仅1960训练目标和460/1324计分帧取特征。读出每初值735更新5880帧，A_ONLY只复用。没有全片关系计算。最终整体入口计时与真实退出状态由启动记录追加。')
 (O/'report.md').write_text('\n\n'.join(txt)+'\n')
