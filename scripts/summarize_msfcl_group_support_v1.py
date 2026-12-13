"""Report completed frozen group-support diagnostics; read existing tables/scores only."""
import argparse,csv,json,hashlib,time,datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

def read(path):
 with open(path) as stream:rows=list(csv.DictReader(stream))
 for r in rows:
  for k,v in r.items():
   if v in ['True','False']:r[k]=v=='True'
   else:
    try:r[k]=float(v)
    except (ValueError,TypeError):pass
 return rows

def source_mean(rows,key):
 # Equal clips within source, equal sources within seed, then equal seeds.
 seeds=sorted(set(r['seed'] for r in rows));out=[]
 for seed in seeds:
  values=[]
  for source in sorted(set(r['source'] for r in rows if r['seed']==seed)):
   a=[float(r[key]) for r in rows if r['seed']==seed and r['source']==source];a=np.asarray(a);a=a[np.isfinite(a)]
   if len(a):values.append(float(a.mean()))
  if values:out.append(float(np.mean(values)))
 return float(np.mean(out)) if out else float('nan')
def write(path,rs):
 if not rs:return
 with open(path,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def table(rs,keys):return '| '+' | '.join(keys)+' |\n|'+ '|'.join(['---']*len(keys))+'|\n'+'\n'.join('| '+' | '.join(str(r.get(k,'')) for k in keys)+' |' for r in rs)+'\n'
def pct(x):return f'{100*x:.3f}%'
def pp(x):return f'{100*x:+.3f} pp'

def run(root):
 start=time.monotonic();out=root/'analysis';out.mkdir(exist_ok=True)
 identity=json.load(open(root/'execution_identity.json'));repo=Path('/media/njupt/8FCD3869E2FAB06F/chenyh/projects/pvst-geometry-dataset-screen');assert hashlib.sha256((repo/'scripts/diagnose_msfcl_group_support_v1.py').read_bytes()).hexdigest()==identity['script_sha256'];assert hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()==identity['protocol_sha256']
 assert json.load(open(root/'complete.json'))['status']=='COMPLETE';exit_files=list(root.glob('*.exit_code'));assert len(exit_files)==1 and exit_files[0].read_text().strip()=='0'
 plan=json.load(open(root/'protocol.json'));mac=read(root/'paired_macro.csv');boot=read(root/'bootstrap.csv');fit=read(root/'fit_log.csv');cv=read(root/'source_coverage.csv');metrics=read(root/'source_metrics.csv');matches=read(root/'matched_confidence.csv');deltas=read(root/'source_deltas.csv');overlap=read(root/'error_overlap.csv')
 records=[json.load(open(p)) for p in (root/'regions').glob('*/*.json')];assert len(records)==162 and len(fit)==16;assert all(r['converged'] for r in fit)
 main=[r for r in mac if r['scope']=='COMBINED'];coverage=[]
 for seed in [17,29]:
  rr=[r for r in cv if r['seed']==seed];counts={k:int(sum(r[k] for r in rr)) for k in ['TP','FN','FP','TN','mixed','pure_E','pure_U']};assert sum(counts[k] for k in ['TP','FN','FP','TN','mixed'])==1324*558
  coverage.append(dict(seed=seed,**counts,cohort=counts['FN']+counts['TN'],cohort_prevalence=counts['FN']/(counts['FN']+counts['TN']),invalid_sources=';'.join(r['source'] for r in rr if not r['has_FN_and_TN'])))
 write(out/'coverage_summary.csv',coverage)
 # Exact pooled matching distance from already saved score/index packets; never replay a model.
 matched=[]
 for seed in [17,29]:
  distance=[];totalmatched=0
  for item in plan['items']:
   if item['scope']=='TRAIN':continue
   path=root/'probes'/f"{seed}_{item['row']['clip']}_scores.npz"
   with np.load(path) as a:
    pairs=a['matched_pairs'];assert len(set(pairs[:,1]))==len(pairs)
    if len(pairs):
     gap=np.abs(a['local_logit'][pairs[:,0]]-a['local_logit'][pairs[:,1]]);assert gap.max()<=.100001;distance.extend(gap.tolist());totalmatched+=len(pairs)
  FN=next(r['FN'] for r in coverage if r['seed']==seed)
  for probe in ['P0','P1','P2','P3','P0_C','P1_C','P2_C','P3_C']:
   rr=[r for r in matches if r['seed']==seed and r['probe']==probe];assert sum(r['matched'] for r in rr)==totalmatched
   matched.append(dict(seed=seed,probe=probe,matched=totalmatched,FN=FN,coverage=totalmatched/FN,sources=len(set(r['source'] for r in rr)),logit_abs_median=float(np.median(distance)),logit_abs_p90=float(np.percentile(distance,90)),win=source_mean(rr,'win'),**{k:source_mean(rr,k) for k in ['local_FN_before_mean','local_TN_before_mean','local_FN_matched_mean','local_TN_matched_mean','space_same_mean_FN_minus_TN','space_cross_mean_FN_minus_TN','time_same_mean_FN_minus_TN','time_cross_mean_FN_minus_TN']}))
 write(out/'matched_summary.csv',matched)
 # Same paired-source logic as the existing result tables, no new classifier fitting.
 win_deltas=[]
 for left,right in [('P2','P1'),('P3','P2'),('P3','P1'),('P2_C','P1_C'),('P3_C','P2_C'),('P3_C','P1_C')]:
  values=[]
  for source in sorted(set(r['source'] for r in matches)):
   per=[]
   for seed in [17,29]:
    a=[r for r in matches if r['source']==source and r['seed']==seed and r['probe']==left];b=[r for r in matches if r['source']==source and r['seed']==seed and r['probe']==right]
    if a and b:per.append(source_mean(a,'win')-source_mean(b,'win'))
   if len(per)==2:values.append(float(np.mean(per)))
  rng=np.random.default_rng(17029);v=np.asarray(values);ci=np.percentile(v[rng.integers(len(v),size=(10000,len(v)))].mean(1),[2.5,97.5]);win_deltas.append(dict(comparison=left+'-'+right,sources=len(v),delta=float(v.mean()),low=float(ci[0]),high=float(ci[1]),improve=int(sum(v>0)),tie=int(sum(v==0)),decline=int(sum(v<0))))
 write(out/'matched_win_deltas.csv',win_deltas)
 sensitivity=[]
 for comp in ['P2-P1','P3-P2','P3-P1','P2_C-P1_C','P3_C-P2_C','P3_C-P1_C']:
  rr=[r for r in deltas if r['scope']=='COMBINED' and r['comparison']==comp];names=sorted(set(r['source'] for r in rr));vals={s:np.mean([r['AP'] for r in rr if r['source']==s]) for s in names};maxsrc=max(vals,key=vals.get)
  sensitivity.append(dict(comparison=comp,largest_AP_source=maxsrc,largest_AP_delta=float(vals[maxsrc]),macro_AP=float(np.mean(list(vals.values()))),without_largest_AP=float(np.mean([v for k,v in vals.items() if k!=maxsrc])),without_traffic4_AP=float(np.mean([v for k,v in vals.items() if k!='traffic_4']))))
 write(out/'sensitivity.csv',sensitivity)
 # Preserve exact pixel coverage from the preceding verified CPU GT count, not truncated mixed counts.
 prior=root.parent/'pvst_msfcl_directional_attribution_analysis_v1/coverage.csv';raw=read(prior);raw=[r for r in raw if r['seed']==17];exact_gt=int(sum(r['edited_pixels'] for r in raw));exact_E=exact_gt-int(sum(r['mixed_edited_pixels'] for r in raw));stored_total=int(sum(r['all_E_pixels'] for r in cv if r['seed']==17));assert exact_E==int(sum(r['E_pixels'] for r in cv if r['seed']==17))
 gt_note=dict(exact_gt_pixels=exact_gt,exact_pure_E_pixels=exact_E,pure_E_coverage=exact_E/exact_gt,stored_foreground_sum=stored_total,difference=exact_gt-stored_total,reason='fractional grid mean multiplied by cell size then int32 truncation in historical cache; mixed-block sum slightly undercounts; cohort labels and probe scores unchanged')
 (out/'coverage_note.json').write_text(json.dumps(gt_note,indent=2))
 log=(root/(exit_files[0].stem+'.log')).read_text();newcount=log.count('EXTRACT ');assert newcount==161;stamp=exit_files[0].name.split('_')[0];wall=exit_files[0].stat().st_mtime-datetime.datetime.strptime(stamp,'%Y%m%dT%H%M%S').replace(tzinfo=ZoneInfo('Asia/Shanghai')).timestamp()
 pilot_seconds=json.load(open(root/'takeout_pilot.json'))['seconds'];cost=dict(launcher_wall_seconds=wall,wall_precision_seconds=1,region_packets=162,new_packets=161,reused_packets=1,takeout_record_seconds_including_pilot=sum(r['seconds'] for r in records),new_takeout_seconds=sum(r['seconds'] for r in records)-pilot_seconds,CPU_fit_seconds=sum(r['seconds'] for r in fit),peak_allocated=max(r['allocated'] for r in records),peak_reserved=max(r['reserved'] for r in records),exit_code=0,new_report_model_forward=0,new_report_probe_fit=0)
 write(out/'pooled_reference.csv',[r for r in metrics if r['source']=='__POOLED__']);(out/'execution_review.json').write_text(json.dumps(cost,indent=2))
 rows=[]
 for r in main:rows.append(dict(探针=r['probe'],来源=int(r['sources']),AP=f"{r['AP']:.5f}",AUROC=f"{r['AUROC']:.5f}",正例参照=pct(r['prevalence']),实际FPR=pct(r['fpr_005']),恢复率=pct(r['recall_005']),同FPR恢复=pct(r['matched_recall_005']),一分恢复=pct(r['recall_01'])))
 bt=[]
 for comp in ['P1-P0','P2-P1','P3-P2','P3-P1','P2_C-P1_C','P3_C-P2_C','P3_C-P1_C']:
  a=next(r for r in boot if r['scope']=='COMBINED' and r['comparison']==comp and r['metric']=='AP');b=next(r for r in boot if r['scope']=='COMBINED' and r['comparison']==comp and r['metric']=='matched_recall_005')
  bt.append(dict(比较=comp,AP差=f"{a['mean']:+.5f}",AP区间=f"[{a['low']:+.5f},{a['high']:+.5f}]",AP升平降=f"{int(a['improve'])}/{int(a['tie'])}/{int(a['decline'])}",恢复差=pp(b['mean']),恢复区间=f"[{b['low']*100:+.2f},{b['high']*100:+.2f}] pp"))
 mt=[]
 for probe in ['P0','P1','P2','P3','P0_C','P1_C','P2_C','P3_C']:
  r=[x for x in matched if x['probe']==probe];mt.append(dict(探针=probe,种子17胜率=pct(r[0]['win']),种子29胜率=pct(r[1]['win']),均值=pct(np.mean([x['win'] for x in r]))))
 text=['# MSFCL 群体取证支持与局部漏检诊断：正式结果','',
 '本轮验证：局部视觉取证已判为正常的区域中，真实候选参考的兼容支持能否区分漏检编辑块FN与正常块TN。与旧成对代理探针不同，本次每个区域只计一次，用首轮实际候选集合的支持统计，拟合来源与开发来源隔离。',
 '实际流程：64训练来源512帧拟合CPU逻辑回归；16开发来源17片1324帧、两个固定MSFCL种子取数。仅13来源具有FN/TN双类，进入主区域AP/AUROC宏平均。主模型未训练、前端未新增提取；本次报告只读已有表和小型探针分数包，没有再回放或重新拟合。',
 '主要结论：同帧支持在1024维局部探针之上有多来源线性增量，局部置信度匹配后仍有区分；跨帧统计的独立低误报增量在覆盖受控版中不稳。不能忽略P0局部分数基线：P3并未稳定超过其低误报恢复率，因此还不能将探针增量写成实际像素定位收益或直接放行新的异常归属模块。','',
 '## 1. 实际完成情况与评价范围','',
 f"complete.json为COMPLETE，启动退出码0；162份区域包齐全，其中本次161份取数、1份复用预检；16个CPU探针全部收敛、无告警。status.json仍停留probe_fitting，是未回写的阶段标记，不是运行未完成；原文件保留，由complete及退出码和齐全结果确认结束。代码/协议摘要与execution_identity.json一致。",
 table([dict(seed=r['seed'],TP=r['TP'],FN=r['FN'],FP=r['FP'],TN=r['TN'],混合=r['mixed'],主任务区域=r['cohort'],无FN来源=r['invalid_sources']) for r in coverage],['seed','TP','FN','FP','TN','混合','主任务区域','无FN来源']),
 f"每种子全范围738792格（纯E47715、纯U658117、混合32960）；来源D08、D09、panda_3无FN，区域AP/AUROC不填0。原8来源有效6、新增8有效7。纯编辑格覆盖真实编辑像素{exact_E:,}/{exact_gt:,}={pct(exact_E/exact_gt)}，其余主要为混合块，本诊断不外推。两个种子是同一帧/区域的重复模型观测，不能当作两倍独立来源。",
 '覆盖计数说明：本轮缓存foreground_count用格均值×格大小再转int32，使混合区总编辑像素少2399；上述覆盖率复用上轮逐像素精确GT计数，没有修改缓存、纯块类别或任何探针成绩。此差异仅影响原all_E_pixels汇总字段，详见analysis/coverage_note.json。',
 '区域LOCAL=mean(sigmoid(内部local像素logit))，≥0.5判编辑；这不同于像素冻结阈值4.90625/4.65625。FN-vs-TN开发集保留自然比例；主表正例参照是13有效来源的宏比例，合并区域正例比例种子17/29为3.622%/3.602%。不使用定阈460帧选择特征或分类器。','',
 '## 2. 区域主表：自然FN/TN分布','',table(rows,['探针','来源','AP','AUROC','正例参照','实际FPR','恢复率','同FPR恢复','一分恢复']),
 'P0=局部平均logit；P1再加关系更新前的1024维局部区域状态；P2再加同帧支持；P3再加跨帧支持。_C表示所有条件共同追加5个参考覆盖变量。列“恢复率”用0.5%区域TN FPR预算，“一分恢复”用1%；“同FPR恢复”使用各视频四条件共同较低可达FPR。均为GT扫阈值排序诊断，**不是部署阈值或像素恢复率**。共同FPR约0.4972%（主四组）/0.4974%（受控四组），细小同分数跳变见原matched_fpr_clips.csv。',
 table(bt,['比较','AP差','AP区间','AP升平降','恢复差','恢复区间']),
 '区间沿用原来源配对Bootstrap10000次，先在来源内平均两个种子，13个来源等权；两个种子不是独立视频。P2−P1及受控版均有较一致增量；P3−P2未受控AP虽小幅为正，恢复区间跨0，而受控版恢复下降1.524 pp且区间跨0。P0的AUROC和低误报读数较强，不应仅因P3的AP更高而省略P0。',
 '原8来源P0/P1/P2/P3 AP=.24961/.30249/.38650/.39475，匹配FPR恢复34.715%/32.298%/36.877%/36.994%；新增8来源AP=.40310/.30774/.36663/.39515，恢复34.997%/15.511%/29.132%/32.417%。因此高维局部探针的跨来源退化，尤其新增集，必须纳入解释。逐种子结果保留macro.csv，原/新增/合并和两种子配对均值保留paired_macro.csv。','',
 '## 3. 相近局部置信度后的区分','',
 f"固定同视频、优先同帧、无放回、平均原始logit差≤0.1匹配。种子17：{matched[0]['matched']}/{matched[0]['FN']} FN匹配（{pct(matched[0]['coverage'])}），差值中位/P90={matched[0]['logit_abs_median']:.6f}/{matched[0]['logit_abs_p90']:.6f}；种子29：{matched[8]['matched']}/{matched[8]['FN']}（{pct(matched[8]['coverage'])}），中位/P90={matched[8]['logit_abs_median']:.6f}/{matched[8]['logit_abs_p90']:.6f}。有效匹配来源13，未匹配FN仍计覆盖分母，未改变caliper。",
 table(mt,['探针','种子17胜率','种子29胜率','均值']),
 '胜率先视频再来源等权，编辑端得分较大记1、并列记0.5。局部分数探针约50%，同帧支持使P2明显高于P1，受控版也保留；P3在受控版反而低于P2，说明额外跨帧参考统计不是稳固优势。真实支持差及前/后局部logit分布见analysis/matched_summary.csv；来源级胜率差及配对区间见matched_win_deltas.csv。此匹配支持不是相同置信度下的实际像素定位试验。','',
 '## 4. 来源集中、拟合与误差边界','',
 'P2−P1 AP最大正贡献为drift_1（+.25231）；去除后仍+.05534。P3−P1去除最大贡献来源后仍+.07288；受控版仍+.06571。因此局部特征以上的AP增量不全由单一来源造成。跨帧P3−P2最大贡献来自airplane，去除后AP差缩至+.00920；受控版去除最大贡献后仅+.00130。analysis/sensitivity.csv同时给保留/排除traffic_4的描述性结果；正式主表从未删来源。',
 'traffic_4两种子均值：P0/P1/P2/P3 AP=.24390/.38565/.34564/.36076，匹配FPR恢复1.909%/4.151%/3.026%/4.025%。受控P1/P2/P3 AP=.39468/.35880/.38242，恢复4.831%/3.796%/4.735%。它没有重现P2超过P1的总体趋势，不能用总体均值宣称解决该来源漏检。',
 '探针各用64训练来源，但有FN样本的训练来源仅22/21。种子17/29拟合样本65879/65876，FN仅343/340（约0.52%）；youtube-8m_clip51贡献214个FN，约占62%。采用预设来源逆样本权重、balanced类别权重与固定C=1，不事后调参。P1–P3训练采样AP接近.998–1.0，而开发AP约.30–.40，反映强烈拟合/迁移差距；不能把训练AP视作群体关系有效的证明。',
 '合并所有区域的描述性AP（两个种子平均）P0/P1/P2/P3约.28769/.29606/.31338/.30902，与来源宏排序不同：合并区域更受大来源及跨视频分数标度影响。原source_metrics.csv的__POOLED__行及analysis/pooled_reference.csv全部保留，不能与来源宏均值混用。',
 '现有真实候选始终每帧8锚点，无GT筛选，排除自身；同帧7或8，跨帧先每帧均值再帧等权。第一轮time分数已读全片描述器，所以P3−P2不能解释为纯时间因果贡献。密集相邻帧仍相关，固定锚点也不保证覆盖异常或真实群体。C控制变量只控制已知数量/缺失信息，不代表消除了全部内容或位置混杂。',
 '## 5. 结论与一个建议','',
 '已有证据支持：在1024维局部探针之外，同帧候选兼容支持有可读的FN/TN判别信息，且在局部置信度匹配和覆盖控制后仍存在。尚不支持：跨帧统计有稳定独立低误报收益、群体支持已改善最终像素定位、或已学会异常端归属。P0局部分数在自然分布下的低误报优势、P1高维拟合过强、traffic_4失效都必须保留。',
 '唯一建议：若继续设计异常归属，优先将**同帧支持作为选择性修正候选证据**，验证标准须先超过P0低误报基准并保护原正确预测；现阶段不宜把额外跨帧统计直接定为有效组件。本轮不实现新模块、不追加实验。','',
 '## 6. 成本、产物与保存','',
 f"用户启动记录20261213T221920_2035263，结束2026-12-13 22:31:12（Asia/Shanghai），按启动文件名秒级时间和退出码mtime估算墙钟{wall:.2f}秒，约11分52秒。区域取数记录合计{cost['takeout_record_seconds_including_pilot']:.2f}秒（含此前复用短测9.29秒），本次新增取数{cost['new_takeout_seconds']:.2f}秒；16个CPU拟合合计{cost['CPU_fit_seconds']:.2f}秒。其余准备/评价/匹配/保存未单独计时，不据差值虚报阶段成本。峰值allocated/reserved={cost['peak_allocated']/2**30:.2f}/{cost['peak_reserved']/2**30:.2f} GiB。",
 '开发34个视频×种子包的LOCAL与正式存档最大误差均0；FINAL/首轮trace一致性沿用已通过的80帧短测，不冒充所有数据的逐边验证。正式诊断无MSFCL更新、新DINO/MoGe/Noiseprint++提取；仅有固定权重取数和16个CPU探针拟合。本次生成报告新增这些计算全部0。',
 '预览preview/index.html已生成四类样例及真实参考位置，按冻结清单顺序首个符合类别者选择，不作为统计证明。收益判定的案例操作点使用GT扫描，不能当作部署示例。初次交付和短预检保留preparation_report.md及仓库msfcl_group_support_probe_v1.md；原自动result_report.md和所有原CSV不改。']
 report='\n\n'.join(text);(out/'report.md').write_text(report)
 old=root/'preparation_report.md'
 if not old.exists():old.write_text((root/'report.md').read_text())
 (root/'report.md').write_text(report)
 elapsed=time.monotonic()-start;review=dict(status='REPORT_COMPLETE',cpu_report_seconds=elapsed,new_training=0,new_model_forward=0,new_probe_fit=0,new_features=0,new_depth=0,diagnostic_completed=True,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (out/'report_execution.json').write_text(json.dumps(review,indent=2));print(json.dumps(review,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();run(args.root)
