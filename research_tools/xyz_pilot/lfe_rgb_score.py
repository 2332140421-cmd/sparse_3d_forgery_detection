"""Reuse unchanged pixel metrics; only new scientific contrasts and kernel summaries."""
import json,time,copy
import numpy as np
import torch
from PIL import Image,ImageDraw
from . import lfe_ablation_score as s
f=s.f;O=f.ROOT/'pvst_msfcl_lfe_rgb_cnn_control_v1';HIST=f.ROOT/'pvst_msfcl_lfe_component_ablation_v1';NEW=('RGB_CNN','RGB_STEM');ORIGINAL_CONTRAST=s.contrast_rows

def contrasts(rows,stage):
 systems={q['system'] for q in rows};definitions={'FULL-FREE_STEM':{'FULL':1,'FREE_STEM':-1}}
 for arm in NEW:
  if arm in systems:definitions['FULL-'+arm]={'FULL':1,arm:-1}
 if 'RGB_STEM' in systems:definitions['FREE_STEM-RGB_STEM']={'FREE_STEM':1,'RGB_STEM':-1}
 index={(r['seed'],r['system'],r['scope'],r['source']):r for r in rows};out=[]
 for seed in [17,29]:
  for scope in ['old','expanded','combined']:
   for source in sorted({r['source'] for r in rows if r['seed']==seed and r['scope']==scope}):
    for name,weights in definitions.items():out.append(dict(seed=seed,scope=scope,source=source,contrast=name,primary=name=='FULL-RGB_CNN',**{k:sum(v*float(index[seed,a,scope,source][k]) for a,v in weights.items()) for k in ['IoU','AP','FPR','recall','matched_recall']}))
 return out

def kernel_statistics(cfg):
 out=[]
 for arm in ['FULL','FREE_STEM']+list(NEW):
  for seed in [17,29]:
   if arm=='FULL':
    ref=next(q for q in f.read(s.FULL/'protocol.json')['initial'] if q['seed']==seed);initial=ref['file'];last=s.FULL/str(seed)/'encoder/epoch05.pt'
   elif arm=='FREE_STEM':initial=HIST/arm/str(seed)/'initial.pt';last=HIST/arm/str(seed)/'encoder/epoch05.pt'
   else:initial=O/arm/str(seed)/'initial.pt';last=O/arm/str(seed)/'encoder/epoch05.pt'
   for epoch,path in [('initial',initial),('epoch5',last)]:
    if not __import__('pathlib').Path(path).exists():continue
    q=torch.load(path,weights_only=True,map_location='cpu');state=q.get('model',q)
    for i in range(1 if arm=='RGB_CNN' else 3):
     w=state[f'residual.{i}.weight'].float()
     if arm=='FULL':
      outer=state[f'residual.{i}.outer'];n=w.shape[-1]**2-1;w=w*outer;w=(w-w.sum((2,3),keepdim=True)/n)*outer+outer/n-(1-outer)
     # Each RGB_CNN output/input-channel kernel remains independent: no cross-color cancellation.
     dc=w.sum((2,3)).abs()/(w.abs().sum((2,3))+1e-12);norm=w.square().sum((2,3)).sqrt();center=w[:,:,w.shape[-1]//2,w.shape[-1]//2]
     for color in range(3):
      select=slice(color*4,(color+1)*4) if arm!='RGB_CNN' else slice(None);ch=0 if arm!='RGB_CNN' else color
      for metric,v in [('DC',dc[select,ch]),('L2',norm[select,ch]),('center',center[select,ch])]:
       vv=v.numpy();out.append(dict(system=arm,seed=seed,epoch=epoch,branch=i,k=w.shape[-1],input_channel=color,metric=metric,n=len(vv),mean=float(vv.mean()),median=float(np.median(vv)),p10=float(np.quantile(vv,.1)),p90=float(np.quantile(vv,.9)),min=float(vv.min()),max=float(vv.max()),calculation='CPU FP32 effective-kernel formula; CUDA last-bit differences not interpreted'))
 f.write(O/'kernel_statistics.csv',out)

def previews(cfg,available):
 dest=O/'cases';dest.mkdir(exist_ok=True);pages=[]
 # Fixed first/middle/last in first old and expanded clips, plus lowest-IoU frame per new model.
 for seed in [17,29]:
  for split in ['old','expanded']:
   row=cfg['sets'][split][0];qs=f.target_rows(row);ii=sorted({0,len(qs)//2,len(qs)-1});pack={}
   for arm in ['FULL','FREE_STEM']+available:
    with np.load(s.path(O,arm,seed,split,row['clip'])) as a:pack[arm]=(a['z'].copy(),list(a['frame']))
   cuts={(r['system'],int(r['seed'])):float(r['threshold']) for r in f.csvrows(O/('RGB_STEM' if 'RGB_STEM' in available else 'RGB_CNN')/'thresholds.csv')}
   for arm in available:
    z,ids=pack[arm];vals=[]
    for j,q in enumerate(qs):
     g=f.image(q['mask'],True,'cpu')[0].numpy();p=z[ids.index(q['frame'])]>=cuts[arm,seed];vals.append((p&g).sum()/max((p|g).sum(),1))
    ii=sorted(set(ii+[int(np.argmin(vals))]))
   for j in ii:
    q=qs[j];g=f.image(q['mask'],True,'cpu')[0].numpy();panels=[Image.open(q['rgb']).convert('RGB'),Image.fromarray(g.astype('uint8')*255).convert('RGB')];labels=['RGB','GT']
    for arm,(z,ids) in pack.items():
     p=z[ids.index(q['frame'])]>=cuts[arm,seed];rgb=np.zeros((240,432,3),np.uint8);rgb[p&g]=[255,255,255];rgb[p&~g]=[255,0,0];rgb[~p&g]=[0,80,255];panels.append(Image.fromarray(rgb));labels.append(arm)
    canvas=Image.new('RGB',(432*len(panels),265))
    draw=ImageDraw.Draw(canvas)
    for k,(im,label) in enumerate(zip(panels,labels)):canvas.paste(im,(432*k,25));draw.text((432*k+5,5),label,fill='white')
    name=f'{seed}_{split}_{q["frame"]}.jpg';canvas.save(dest/name);pages.append(f'<p>{seed} {row["clip"]}/{q["frame"]}</p><img width="100%" src="{name}">')
 (dest/'index.html').write_text('<meta charset="utf-8"><p>白=TP，红=FP，蓝=FN；固定首中末及各新模型最低IoU帧，非部署选样。</p>'+''.join(pages))

def summarize(cfg,fixture=False):
 s.O=O;s.contrast_rows=contrasts
 available=[a for a in NEW if all((O/a/str(seed)/'predictions/real').exists() for seed in [17,29])]
 if fixture:available=list(NEW)
 if not available:raise RuntimeError('No complete new predictions; training will not be restarted by summary-only')
 stage='RGB_STEM' if 'RGB_STEM' in available else 'RGB_CNN';local=copy.deepcopy(cfg);local['stages'][stage]=['FREE_STEM']+available
 result=s.summarize(local,stage,fixture)
 dest=O/'smoke/pipeline'/stage if fixture else O/stage
 text=(dest/'report.md').read_text().replace('2×2的匹配召回使用四组共同操作点，避免把不同配对的点相加。','汇总匹配召回使用当前可用条件的共同操作点；主比较另用matched_sources.csv的成对匹配点。').replace('LFE核心模块消融','LFE与普通RGB卷积对照').replace('主对比FULL−DENSE_ONLY的IoU；其余为探索性。区域效应不分摊LFE与视觉基线差距。','主对比FULL−RGB_CNN的前景IoU；FREE_STEM−RGB_STEM检验自由核初始条件，其余为背景或探索性。系统差异包含容量与辅助监督，不能分摊机制贡献。')
 # Parent scorer primary marker is region-specific; correct the new registered primary in raw table.
 rr=f.csvrows(dest/'contrast_summary.csv')
 for q in rr:q['primary']=q['contrast']=='FULL-RGB_CNN' and q['metric']=='IoU'
 f.write(dest/'contrast_summary.csv',rr)
 primary=[q for q in rr if q['scope']=='combined' and q['contrast']=='FULL-RGB_CNN' and q['metric']=='IoU']
 if primary:
  q=primary[0];lo,hi=float(q['CI_low']),float(q['CI_high']);verdict='接近的较强证据' if lo>-.01 and hi<.01 else 'FULL具有实用优势' if lo>.01 else 'RGB_CNN具有实用优势' if hi<-.01 else '证据不确定'
  text+='\n预设IoU实用差距±1个百分点判定：'+verdict+'。该标准属于本研究，不是领域等效性公认标准。IoU接近不等于低误报及真片性能等效。\n'
 (dest/'report.md').write_text(text)
 if not fixture:kernel_statistics(cfg);previews(cfg,available);learning_curves(dest);(O/'report.md').write_text(text+'\n核统计见kernel_statistics.csv；固定及最低IoU案例见cases/index.html。开发来源经多次研究使用；不自动追加训练。\n')
 return result

def learning_curves(dest):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 rr=f.csvrows(dest/'monitor_macro.csv');fig,ax=plt.subplots(figsize=(9,5))
 for arm in sorted({q['arm'] for q in rr}):
  for seed in ['17','29']:
   for group in ['train64','cal_full']:
    qs=[q for q in rr if q['arm']==arm and q['seed']==seed and q['group']==group]
    if qs:ax.plot([int(q['step']) for q in qs],[float(q['AP']) for q in qs],label=f'{arm}/{seed}/{group}',linestyle='-' if group=='cal_full' else '--')
 ax.set(xlabel='update',ylabel='source-macro Pixel AP');ax.legend(fontsize=6);fig.tight_layout();fig.savefig(dest/'training_calibration_AP.png',dpi=150);plt.close(fig)
