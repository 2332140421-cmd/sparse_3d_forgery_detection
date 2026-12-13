"""Supplement frozen MSFCL attribution CSVs; no torch/model/prediction loading."""
import argparse,csv,json,time,hashlib
from collections import Counter
from pathlib import Path
import numpy as np

def read(p):
 rows=list(csv.DictReader(open(p)))
 for r in rows:
  for k,v in r.items():
   try:r[k]=float(v)
   except (ValueError,TypeError):pass
 return rows

def write(p,rs):
 if not rs:return
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def avg(v):
 a=np.asarray(v,dtype=float);a=a[np.isfinite(a)];return float(a.mean()) if len(a) else np.nan
def ratio(a,b):return a/b if b else np.nan
def basic(rs,base):
 out=dict(n=len(rs),fraction=ratio(len(rs),len(base)),sources=len(set(r['source'] for r in rs)))
 for k in ['dE','dU','G','Gpositive','accL','accF','acc_delta','Q1','Q2','Q3','Q4']:
  out[k]=avg([r[k] for r in rs])
 for k in ['dE','dU','G','local_gap']:
  a=[r[k] for r in rs];out[k+'_median']=float(np.median(a)) if a else np.nan
  if k=='local_gap':
   for q in [10,90]:out[k+'_p'+str(q)]=float(np.percentile(a,q)) if a else np.nan
 out.update(wrong=sum(r['accL']==0 for r in rs),correct=sum(r['accL']==1 for r in rs),tied=sum(r['accL']==.5 for r in rs),corrected=sum(r['transition']=='corrected' for r in rs),broken=sum(r['transition']=='broken' for r in rs))
 out['wrong_sources']=len(set(r['source'] for r in rs if r['accL']==0));out['correct_sources']=len(set(r['source'] for r in rs if r['accL']==1))
 out['correction_rate']=ratio(out['corrected'],out['wrong']);out['break_rate']=ratio(out['broken'],out['correct']);return out
COUNT={'n','sources','wrong','correct','tied','corrected','broken','wrong_sources','correct_sources'}
def summarize(rs,base,aggregation):
 out=basic(rs,base)
 if aggregation=='pooled':return out
 leaf=[]
 for seed,src,clip in sorted(set((r['seed'],r['source'],r['clip']) for r in base)):
  bb=[r for r in base if (r['seed'],r['source'],r['clip'])==(seed,src,clip)];rr=[r for r in rs if (r['seed'],r['source'],r['clip'])==(seed,src,clip)];leaf.append((seed,src,basic(rr,bb)))
 for k in out:
  if k in COUNT:continue
  perseed=[]
  for seed in sorted(set(x[0] for x in leaf)):
   persource=[avg([v[k] for t,s,v in leaf if t==seed and s==src]) for src in sorted(set(s for t,s,v in leaf if t==seed))];perseed.append(avg(persource))
  out[k]=avg(perseed)
 return out

def pixel(rs):
 keys=['P','N','miss','found','tp','lost','fp','removed','tn','added'];o={k:sum(r[k] for r in rs) for k in keys}
 o.update(net_recovered=o['found']-o['lost'],local_recall=ratio(o['tp'],o['P']),final_recall=ratio(o['tp']+o['found']-o['lost'],o['P']),recovery=ratio(o['found'],o['miss']),damage=ratio(o['lost'],o['tp']),net_fp=o['added']-o['removed'],local_FPR=ratio(o['fp'],o['N']),final_FPR=ratio(o['fp']+o['added']-o['removed'],o['N']),fp_removal=ratio(o['removed'],o['fp']),normal_protection=1-ratio(o['added'],o['tn']),unique_E=sum(r['label']=='E' for r in rs),unique_U=sum(r['label']=='U' for r in rs));return o

def main(root):
 start=time.monotonic();out=root/'supplement';out.mkdir(exist_ok=True);pairs=read(root/'pair_statistics.csv');ep=read(root/'endpoint_pixel_transitions.csv');assert len(pairs)==4352
 lookup={(r['seed'],r['clip'],r['frame'],r['cell']):r for r in ep};assert len(lookup)==len(ep)
 scopes={'OLD_DEV':lambda r:r['scope']=='OLD_DEV','EXPANDED':lambda r:r['scope']=='EXPANDED','COMBINED':lambda r:True}
 quadrants=[];difficulty=[];saturation=[];ranking=[];samecross=[];pixels=[];joint=[];traffic=[];sensitivity=[]
 for scope,select in scopes.items():
  for seed in [17,29,'paired_mean']:
   base=[r for r in pairs if select(r) and (seed=='paired_mean' or r['seed']==seed)];ee=[r for r in ep if select(r) and (seed=='paired_mean' or r['seed']==seed)]
   for aggregation in ['pooled','source_macro']:
    key=dict(scope=scope,seed=seed,aggregation=aggregation)
    for q in ['Q1','Q2','Q3','Q4','E_zero_only','U_zero_only','both_zero']:
     rr=[r for r in base if r['quadrant']==q] if q.startswith('Q') else [r for r in base if (r['dE']==0 and r['dU']!=0 if q=='E_zero_only' else r['dU']==0 and r['dE']!=0 if q=='U_zero_only' else r['dE']==r['dU']==0)]
     quadrants.append(dict(**key,quadrant=q,**summarize(rr,base,aggregation)))
    for b in range(4):
     rr=[r for r in base if r['difficulty']==b];difficulty.append(dict(**key,bin=b,**summarize(rr,base,aggregation)))
    for kind in ['wrong','tie','correct']:
     rr=[r for r in base if r['accL']==dict(wrong=0,tie=.5,correct=1)[kind]];ranking.append(dict(**key,initial=kind,**summarize(rr,base,aggregation)))
    for cross in [0,1]:
     rr=[r for r in base if int(r['E_frame']!=r['U_frame'])==cross];assert all(r['cross']==cross for r in rr);samecross.append(dict(**key,cross=cross,**summarize(rr,base,aggregation)))
    for keep in [True,False]:
     rr=[r for r in base if keep or r['source']!='traffic_4'];sensitivity.append(dict(**key,include_traffic_4=keep,**summarize(rr,rr,aggregation)))
    po=pixel(ee)
    if aggregation=='source_macro':
     leaves=[]
     for t,src,c in sorted(set((r['seed'],r['source'],r['clip']) for r in ee)):
      leaves.append((t,src,pixel([r for r in ee if (r['seed'],r['source'],r['clip'])==(t,src,c)])))
     for k in ['local_recall','final_recall','recovery','damage','local_FPR','final_FPR','fp_removal','normal_protection']:
      po[k]=avg([avg([avg([v[k] for tt,ss,v in leaves if tt==t and ss==src]) for src in sorted(set(ss for tt,ss,v in leaves if tt==t))]) for t in sorted(set(t for t,_,_ in leaves))])
    pixels.append(dict(**key,**po))
   # paired samples are repeat observations, counts not unique across seeds
   eligible=[r for r in base if r['eligible_joint']==1]
   for category in ['A','B','C','D']:
    rr=[]
    for r in eligible:
     E=lookup[r['seed'],r['clip'],r['E_frame'],r['E_cell']];U=lookup[r['seed'],r['clip'],r['U_frame'],r['U_cell']];recovered=E['found']>0;newfp=U['added']>0
     k='B' if recovered and newfp else 'A' if recovered else 'D' if newfp else 'C'
     if k==category:rr.append(r)
    for aggregation in ['pooled','source_macro']:
     sums=summarize(rr,eligible,aggregation);rec=[lookup[r['seed'],r['clip'],r['E_frame'],r['E_cell']] for r in rr]
     joint.append(dict(scope=scope,seed=seed,category=category,aggregation=aggregation,eligible_den=len(eligible),**sums,recovered_fraction_mean=avg([ratio(e['found'],e['miss']) for e in rec]),recovered_fraction_median=float(np.median([ratio(e['found'],e['miss']) for e in rec])) if rec else np.nan,net_fraction_mean=avg([ratio(e['found']-e['lost'],e['P']) for e in rec])))
   hard=[r for r in base if r['difficulty']==0]
   for sat in ['both_below_0.1','both_above_0.9','other']:
    def cls(r):return 'both_below_0.1' if r['pEL']<.1 and r['pUL']<.1 else 'both_above_0.9' if r['pEL']>.9 and r['pUL']>.9 else 'other'
    rr=[r for r in hard if cls(r)==sat]
    for aggregation in ['pooled','source_macro']:saturation.append(dict(scope=scope,seed=seed,saturation=sat,aggregation=aggregation,**summarize(rr,hard,aggregation)))
   if scope=='COMBINED' and seed!='paired_mean':
    rr=[r for r in base if r['source']=='traffic_4'];broken=[r for r in rr if r['transition']=='broken'];ec=Counter((r['E_frame'],r['E_cell']) for r in broken);uc=Counter((r['U_frame'],r['U_cell']) for r in broken);ends=[r for r in ee if r['source']=='traffic_4'];pp=pixel(ends)
    traffic.append(dict(seed=seed,**basic(rr,rr),broken_unique_E=len(ec),broken_unique_U=len(uc),broken_E_frames=len(set(f for f,c in ec)),broken_U_frames=len(set(f for f,c in uc)),broken_all_frames=len(set(f for f,c in list(ec)+list(uc))),max_E_repeated=max(ec.values(),default=0),max_U_repeated=max(uc.values(),default=0),top_E_share=ratio(max(ec.values(),default=0),len(broken)),broken_hard=sum(r['difficulty']==0 for r in broken),broken_hard_fraction=avg([r['difficulty']==0 for r in broken]),**{'pixel_'+k:v for k,v in pp.items()}))
 for n,rs in [('quadrant_summary.csv',quadrants),('difficulty_summary.csv',difficulty),('saturation.csv',saturation),('initial_ranking.csv',ranking),('same_cross_summary.csv',samecross),('endpoint_recovery.csv',pixels),('joint_behavior.csv',joint),('traffic_4_analysis.csv',traffic),('sensitivity.csv',sensitivity)]:write(out/n,rs)
 # carry existing tolerance without resampling; no new logit tolerance selection
 tol=[]
 for seed in [17,29]:
  rr=[r for r in pairs if r['seed']==seed];tol.append(dict(seed=seed,epsilon=1e-6,small=sum(r['tolerance_quadrant']=='zero_or_small' for r in rr),strict_zero=sum(r['zero'] for r in rr)))
 write(out/'tolerance.csv',tol)
 elapsed=time.monotonic()-start;(out/'execution.json').write_text(json.dumps(dict(cpu_seconds=elapsed,exit_code=0,inputs={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['pair_statistics.csv','endpoint_pixel_transitions.csv']},new_training=0,new_checkpoint_load=0,new_forward=0,new_gpu=0,new_features=0),indent=2))
 print('CPU seconds',elapsed,'output',out,flush=True)

def make_report(root):
 from PIL import Image,ImageDraw
 started=time.monotonic();o=root/'supplement'
 tables={n:read(o/(n+'.csv')) for n in ['quadrant_summary','difficulty_summary','endpoint_recovery','joint_behavior','traffic_4_analysis','same_cross_summary','saturation','initial_ranking','sensitivity']}
 def get(name,seed='paired_mean',aggregation='source_macro'):
  return [r for r in tables[name] if r.get('scope','COMBINED')=='COMBINED' and r.get('seed')==seed and r.get('aggregation',aggregation)==aggregation]
 def pct(x):return f'{100*x:.3f}%' if np.isfinite(x) else '不可计算'
 def pp(x):return f'{100*x:+.3f} pp'
 def fmt(x):return f'{x:+.3f}' if np.isfinite(x) else '不可计算'
 def tab(rows,columns):return '| '+' | '.join(columns)+' |\n|'+ '|'.join(['---']*len(columns))+'|\n'+'\n'.join('| '+' | '.join(str(r.get(k,'')) for k in columns)+' |' for r in rows)+'\n'
 q=get('quadrant_summary');d=get('difficulty_summary');p=get('endpoint_recovery');tr=tables['traffic_4_analysis'];cr=get('same_cross_summary');jo=get('joint_behavior','paired_mean','pooled');sat=get('saturation','paired_mean','pooled')
 qs=[]
 for r in q:
  if not r['quadrant'].startswith('Q'):continue
  qs.append(dict(象限=r['quadrant'],对观测=int(r['n']),来源比例=pct(r['fraction']),ΔE=fmt(r['dE']),ΔU=fmt(r['dU']),G=fmt(r['G']),排序=f"{pct(r['accL'])}→{pct(r['accF'])}",纠正=int(r['corrected']),破坏=int(r['broken'])))
 ds=[]
 for r in d:
  pooled=next(x for x in get('difficulty_summary','paired_mean','pooled') if x['bin']==r['bin'])
  ds.append(dict(概率差=['[0,.05]','(.05,.15]','(.15,.30]','(.30,1]'][int(r['bin'])],对观测=int(r['n']),来源=int(r['sources']),来源占比=pct(r['fraction']),LOCAL=pct(r['accL']),FINAL=pct(r['accF']),宏差=pp(r['acc_delta']),合并差=pp(pooled['acc_delta']),原错误=int(r['wrong']),纠正=int(r['corrected']),原正确=int(r['correct']),破坏=int(r['broken'])))
 ps=[]
 for seed in [17,29]:
  r=get('endpoint_recovery',seed)[0];po=get('endpoint_recovery',seed,'pooled')[0]
  ps.append(dict(seed=seed,E像素=int(r['P']),原正确=int(r['tp']),原漏检=int(r['miss']),补回=int(r['found']),新漏检=int(r['lost']),净补回=int(r['net_recovered']),恢复率_宏=pct(r['recovery']),恢复率_合并=pct(po['recovery']),破坏率_宏=pct(r['damage']),破坏率_合并=pct(po['damage']),保护率_宏=pct(r['normal_protection'])))
 ts=[dict(seed=int(r['seed']),对数=int(r['n']),LOCAL=pct(r['accL']),FINAL=pct(r['accF']),差=pp(r['acc_delta']),纠正=int(r['corrected']),破坏=int(r['broken']),ΔE=fmt(r['dE']),ΔU=fmt(r['dU']),G=fmt(r['G']),Q3=pct(r['Q3']),E_U唯一=f"{int(r['broken_unique_E'])}/{int(r['broken_unique_U'])}",涉及帧=int(r['broken_all_frames'])) for r in tr]
 cs=[dict(范围='同帧' if r['cross']==0 else '跨帧',对观测=int(r['n']),来源=int(r['sources']),LOCAL=pct(r['accL']),FINAL=pct(r['accF']),差=pp(r['acc_delta']),纠正=int(r['corrected']),破坏=int(r['broken']),Q1=pct(r['Q1']),Q2=pct(r['Q2']),Q3=pct(r['Q3']),Q4=pct(r['Q4']),G=fmt(r['G']),ΔE=fmt(r['dE']),ΔU=fmt(r['dU'])) for r in cr]
 # Representative broken cases: first two per seed in original archived sample order, not by effect magnitude.
 manifest=root.parent/'pvst_diffueraser_forensic_compatibility_v2_expanded_eval_v1/manifest.json';md=json.load(open(manifest));row=next(r for r in md['expanded'] if r['source']=='traffic_4');paths={int(t):s for t,s in row['frames']};pairs=read(root/'pair_statistics.csv');examples=[];preview=o/'traffic_4_examples';preview.mkdir(exist_ok=True)
 for seed in [17,29]:
  broken=[r for r in pairs if r['source']=='traffic_4' and r['seed']==seed and r['transition']=='broken']
  for k,r in enumerate(broken[:2]):
   canvas=Image.new('RGB',(864,530),'white');draw=ImageDraw.Draw(canvas)
   for col,side in enumerate(['E','U']):
    frame=int(r[side+'_frame']);cell=int(r[side+'_cell']);x=cell%31*14;y=cell//31*14
    im=Image.open(paths[frame]).convert('RGB');gt=Image.open(row['targets'][str(frame)]).convert('RGB');assert im.size==gt.size==(432,240)
    for img in [im,gt]:ImageDraw.Draw(img).rectangle((x,y,min(x+13,431),min(y+13,239)),outline='red' if side=='E' else 'lime',width=2)
    canvas.paste(im,(col*432,0));canvas.paste(gt,(col*432,280));draw.text((col*432,242),f"{side}: frame={frame}, cell={cell}",fill='black');draw.text((col*432,258),f"L={r['z'+side+'L']:.4f}; F={r['z'+side+'F']:.4f}",fill='black')
   filename=f'seed{seed}_case{k+1}.png';canvas.save(preview/filename);examples.append(dict(seed=seed,case=k+1,E_frame=r['E_frame'],E_cell=r['E_cell'],U_frame=r['U_frame'],U_cell=r['U_cell'],pEL=r['pEL'],pUL=r['pUL'],zEL=r['zEL'],zEF=r['zEF'],zUL=r['zUL'],zUF=r['zUF'],quadrant=r['quadrant'],image=filename))
 write(o/'traffic_4_examples.csv',examples);(preview/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>traffic_4 排序破坏示例</h1><p>每种子按原采样顺序前两对，不按效应大小选择。上排待测RGB，下排已有GT，红框E、绿框U。不能从画面断言编辑机制或单边因果。</p>'+''.join('<p>'+str(r)+'</p><img width="864" src="'+r['image']+'">' for r in examples))
 report=['# MSFCL 异常归属方向补充统计','',
 '本轮核心工作：复用上一轮区域对及唯一端点CSV，补充困难区域、修正象限、恢复与保护、traffic_4及同帧／跨帧统计。实际流程只读取两份既有CSV；四张示例另直接读取已有RGB和GT，仅用于展示。结果显示选择性增强占主要比例，但排序破坏集中在共同抑制与困难概率区间，不能据此证明已经掌握正确归属。',
 '## 口径','',
 '主范围固定16来源、17片、1324帧、两个种子。每种子2176个无序去重代理E-U对；两种子计数4352是重复模型观测，不是4352个独立视频或物理区域对。端点只来自正式抽样，非实际消息边。来源宏统计按视频→来源等权→种子等权；条件分层无样本来源不填0，具体有效来源见CSV。原8／新8关键结果仍是+0.391／−2.295 pp，直接复用上轮，不重复预测。',
 '表中“对观测、纠正、破坏”等为两个种子合并计数，比例／均值／中位数／排序率默认来源宏平均；不能由该计数反推宏比例。CSV的aggregation=pooled另给真正的合并比率，source_macro给先视频后来源的比率。宏中位数是各片条件分布中位数经来源、种子平均，不是全体对的中位数。种子17／29的全部表均单列，paired_mean行仅比例为配对平均，计数仍是两次观测之和。分母0的比率为NaN（不可计算），不填0。',
 '## 表1 四象限行为','',tab(qs,['象限','对观测','来源比例','ΔE','ΔU','G','排序','纠正','破坏']),
 'Q1为编辑增／正常降；Q2双增；Q3双降；Q4编辑降／正常增。主行为是Q1，而不是共同增强。严格单端零／双端零均为0；沿用1e−6容差，近零数见tolerance.csv（未重新选容差）。完整均值、中位数、G>0比例及每种子数据见quadrant_summary.csv。纠正12次中9次在Q1、3次在Q3；破坏55次中49次在Q3、6次在Q4。Q3不自动失败：大多数双降对没有翻转，须看排序及阈值。',
 '## 表2 局部困难程度（本轮重点）','',tab(ds,['概率差','对观测','来源','来源占比','LOCAL','FINAL','宏差','合并差','原错误','纠正','原正确','破坏']),
 '概率差≤.05子集：来源宏+0.730 pp，但合并对从88.646%降至83.734%（−4.913 pp）；纠正10/104个原错误（9.615%），破坏55/812个原正确（6.773%）。来源宏条件纠正率32.813%、破坏率2.695%使用不同来源条件分母，不能拿来反推10/104或55/812。差异来自少量对来源与多对来源等权，以及traffic_4在困难子集中较重；主结果与合并计数都必须保留，不能只引用宏增益。',
 '其余区间：(.05,.15]纠正2/11（18.182%）、破坏0/227；(.15,.30]纠正0/6、破坏0/199；(.30,1]纠正0/14、破坏0/2979。后三层无并列。全体初始错误135次纠正12次（合并8.889%）；原正确4217次破坏55次（1.304%）；初始并列0。initial_ranking.csv列三类的修正方向、象限和最终结果；不能只看错例恢复率。',
 '简单对确有较大贡献：概率差>.30占来源宏70.557%、对计数2993/4352（68.773%），局部来源宏排序98.844%。但“概率差小”不是纯粹困难：≤.05的916次观测中，906次两端均<.1、5次两端均>.9、其余仅5次。对应有符号局部logit差P10/中位/P90为：低分饱和−0.343/3.488/7.127，高分饱和1.578/1.893/2.702，其余−0.185/−0.144/0.865。大量小概率差仍有明显logit分差。saturation.csv保留两种子和宏／合并分布。证据不足以认定对真正接近操作点的困难对有稳定收益。',
 '## 表3 编辑端恢复与正常端保护','',tab(ps,['seed','E像素','原正确','原漏检','补回','新漏检','净补回','恢复率_宏','恢复率_合并','破坏率_宏','破坏率_合并','保护率_宏']),
 '每个种子唯一编辑端像素372822、正常端背景401984；两个种子重复观察同一像素集合，不能合为双倍独立样本。恢复率=found/miss，破坏率=lost/tp。宏破坏率对小分母敏感，例如traffic_4种子29只有1个原正确像素，随后漏掉，不能据此解读成大面积损害。',
 tab([dict(seed=seed,口径=agg,局部召回=pct(get('endpoint_recovery',seed,agg)[0]['local_recall']),最终召回=pct(get('endpoint_recovery',seed,agg)[0]['final_recall']),局部FPR=pct(get('endpoint_recovery',seed,agg)[0]['local_FPR']),最终FPR=pct(get('endpoint_recovery',seed,agg)[0]['final_FPR'])) for seed in [17,29] for agg in ['source_macro','pooled']],['seed','口径','局部召回','最终召回','局部FPR','最终FPR']),
 '正常端种子17／29：原正确背景401864／401835，原误报120／149，消除3／4，新增72／44，净误报+69／+40；合并误报消除率2.500%／2.685%，正常保护率99.9821%／99.9891%。这批纯U端保护相对良好，不能证明全画面／混合块都不存在保护缺口。',
 '联合条件（E原有漏检、U原无误报）分母为3291对观测：A恢复且保护1113/3291=33.820%，B恢复但新增误报1/3291=0.030%，C不恢复且无新增误报2177/3291=66.150%，D不恢复且新增误报0。来源宏A/B/C/D为43.382%/0.108%/56.511%/0；不是由合并计数相除。A内恢复比例均值54.491%、中位51.323%，净编辑召回变化均值+20.501 pp；C内无补回且净变化均值−0.355 pp。此处A成功仍是至少恢复一像素，不等于整块恢复；完整每种子、分母及部分恢复量见joint_behavior.csv。',
 '## 表4 traffic_4与敏感性','',tab(ts,['seed','对数','LOCAL','FINAL','差','纠正','破坏','ΔE','ΔU','G','Q3','E_U唯一','涉及帧']),
 '两个种子分别18/23次破坏，均属于概率差≤.05；涉及E帧16/20、U帧18/22、两端并集25/29帧。每个破坏端点在该种子中只出现一次（最大频次1），并非少数重复端点膨胀。41/55=74.545%的全部排序破坏来自此来源，说明来源集中，但不能说只由一两帧导致。未作模型回放，不能确定抑制来自某条边。',
 '固定阈值下，traffic_4种子17：22560编辑像素原全漏，补回12、无新增漏检，召回0→0.0532%；种子29：原仅1像素检出，新增漏检1，召回0.00443%→0。两个种子的24192正常端背景像素均无误报。排序严重退化不等于新增了同等数量的像素漏检：这些编辑区原本已几乎全空。',
 '保留traffic_4的来源宏排序97.009%→96.057%（−0.952 pp）；去除该来源的描述性敏感性98.763%→98.815%（+0.052 pp）。不改变主范围，不据后者宣称稳定增益。traffic_4_examples/index.html提供按原采样顺序每种子前两例，共4例，原RGB与GT并排标E/U及L/F；不按最大损害挑选、不主观推断伪造机制。',
 '## 表5 同帧与跨帧代理对','',tab(cs,['范围','对观测','来源','LOCAL','FINAL','差','纠正','破坏','Q1','Q2','Q3','Q4','G','ΔE','ΔU']),
 '按E_frame与U_frame真实原帧号比较，并与原cross字段断言一致；不使用space/time评分名分类。两类均无稳定正向排序增量，这不是同帧／跨帧模型训练对照，也不能将一对行为归因于其消息边。',
 '## 判断与唯一优先方向','',
 '1. 97.009%的纯块排序较大程度由明显分离的对贡献，存在天花板；不过这些对的存在不削弱正确排序保护的必要性。\n2. 局部困难子集有少量纠正，但宏微口径相反、饱和严重，尚无稳定收益证据。\n3. 当前主要选择性增E降U，其次共同抑制；不是普遍双端增强。\n4. 抽样纯正常端保护较好，当前证据不支持将正常端保护缺口视为主瓶颈。\n5. 排序损失来源集中于traffic_4，但非少量重复端点或一两帧；共同抑制编辑端是直接观察，原因尚未定位。',
 '唯一建议：优先研究“选择性关系修正”应在何时保留原局部排序、避免无收益的编辑端过度抑制。现有证据比新增群体支持或关系可靠性头更直接支持这一问题；也不足以单独证明必须增加有向归属监督。先以减少原正确排序破坏且保留实际补检为验证标准，不据本轮自动新增模块或训练。',
 '## 文件与执行','',
 '本轮只读上级pair_statistics.csv、endpoint_pixel_transitions.csv（输入摘要见execution.json）。上轮完整统计及阈值不改；seed17=4.90625、seed29=4.65625直接继承端点转移，不重新扫阈值。没有加载预测NPZ、检查点或神经网络，没有GPU、训练、下载、深度或特征计算。代表图只读既有manifest、RGB、GT。',
 '补充CSV：quadrant_summary、difficulty_summary、endpoint_recovery、traffic_4_analysis、same_cross_summary、saturation、initial_ranking、joint_behavior、sensitivity及tolerance。每表scope区分OLD_DEV/EXPANDED/COMBINED，seed分别记录17/29及paired_mean，aggregation区分pooled/source_macro。原source层细表直接引用上级source_deltas.csv及local_difficulty.csv，不重复复制。',
 f"CPU统计耗时{json.load(open(o/'execution.json'))['cpu_seconds']:.3f}秒，退出码0（权限审批等待不计CPU）。图表和中文整理另计。新增训练、检查点加载、模型前向、GPU、特征和深度计算均0。",
 '复算：python3 scripts/supplement_msfcl_directional_attribution_v1.py --root '+str(root)]
 (o/'report.md').write_text('\n\n'.join(report));print('Report',o/'report.md','report_and_examples_seconds',time.monotonic()-started)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root);make_report(a.root)
