"""Frozen scalar-forensic interventions and cross-decoding; no detector training."""
import sys,json,time,hashlib,argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnose_msfcl_group_support_v1 import ROOT,V,EX,save,write,digest,load_model,archived
O=ROOT/'pvst_msfcl_forensic_input_intervention_v1'
START=time.monotonic()
def read(p):return json.loads(p.read_text())
def log(*s):print(round(time.monotonic()-START,2),*s,flush=True)
def permutation(clip,seed):
 rng=np.random.default_rng(seed+int(hashlib.sha256(clip.encode()).hexdigest()[:8],16))
 p=np.arange(558)
 # all full14x14, right14x12, bottom2x14. singleton bottom-right unchanged.
 groups=[np.arange(558).reshape(18,31)[:17,:30].ravel(),np.arange(17)*31+30,527+np.arange(30)]
 for g in groups:
  order=rng.permutation(g);p[order]=np.roll(order,1)
 assert np.array_equal(np.sort(p),np.arange(558))
 assert (p[np.concatenate(groups)]!=np.concatenate(groups)).all()
 return p,groups

def plan():
 O.mkdir(exist_ok=True)
 cfg=read(V/'config.json');assert all(digest(Path(f))==h for f,h in cfg['code'].items())
 m=read(EX/'manifest.json');p=read(V/'protocol.json')
 items=[dict(scope=s,index=i,row=r) for s,k in [('OLD_DEV','old'),('EXPANDED','expanded')] for i,r in enumerate(m[k])]
 assert len({r['row']['source'] for r in items})==16 and sum(len(r['row']['targets']) for r in items)==1324
 assert not ({x['row']['source'] for x in items}&(set(p['protected_sources'])|{r['source'] for r in p['sets']['train']+p['sets']['calibration']}))
 identity=dict(items=items,model=cfg,seeds=[17,29],permutation_seeds=[101,202,303],thresholds=__import__('research_tools.xyz_pilot.expanded_v2',fromlist=['thresholds']).thresholds())
 identity['thresholds']={str(k):v for k,v in identity['thresholds'].items()}
 identity['permutations']={r['row']['clip']:{str(s):permutation(r['row']['clip'],s)[0].tolist() for s in [101,202,303]} for r in items}
 identity['protocol_sha']=digest(V/'protocol.json');identity['expanded_sha']=digest(EX/'manifest.json')
 from research_tools.xyz_pilot import expanded_v2 as ex
 weights={str(k):dict(path=str(ex.weight(str(k),'COMPAT_C_V2')),sha=digest(ex.weight(str(k),'COMPAT_C_V2'))) for k in [17,29]}
 if (O/'weights.json').exists():assert read(O/'weights.json')==weights
 else:save(O/'weights.json',weights)
 if (O/'protocol.json').exists():assert read(O/'protocol.json')==identity
 else:save(O/'protocol.json',identity)
 return items,p

def takeout(items,p,smoke=False,seeds=(17,29)):
 import torch
 from unittest.mock import patch
 from research_tools.xyz_pilot import compatibility_v2_run as v2,expanded_v2 as ex
 for seed in seeds:
  model=load_model(seed);assert not model.training and not any(a.requires_grad for a in model.parameters())
  for item in items:
   r=item['row'];dest=O/'predictions'/str(seed)/(r['clip']+'.npz');dest.parent.mkdir(exist_ok=True,parents=True)
   if dest.exists() and dest.with_suffix('.json').exists():
    assert max(x['max'] for x in read(dest.with_suffix('.json'))['checks'].values() if isinstance(x,dict))<1e-4
    continue
   tic=time.monotonic();torch.cuda.reset_peak_memory_stats();records={};expanded=item['scope']=='EXPANDED';fr=EX if expanded else v2.v1.OUT;sr=EX if expanded else V
   pp=dict(p)
   if expanded:pp['cache_routes']={f"{r['id']}/{i}":str(fr/'features'/r['id']/f'{i:05}.pt') for i,_ in r['frames']}
   assert all((sr/'a_states_deterministic'/r['id']/f'{i:05}.pt').exists() for i,_ in r['frames'])
   with patch.object(v2,'OUT',sr),patch.object(v2.v1,'OUT',fr),patch.object(v2.core,'atomic_torch',side_effect=RuntimeError('Read-only caches')),torch.inference_mode():
    original_detail=v2.old.detail
    def cpu_detail(*a,**kw):
     return tuple(t.cpu() for t in original_detail(*a,**kw))
    with patch.object(v2.old,'detail',side_effect=cpu_detail):
     inp,detail,prep=v2.prepare(model,pp,r)
    B,N,ids,refs,sel=inp
    log("prepared CPU details",seed,r["clip"],len(detail),prep)
    def decode(state):
     out=[]
     for f,s in zip(detail,state):
      device_detail=tuple(t.to('cuda') for t in f)
      out.append(v2.old.decode(model.base,model.base.pixel,device_detail,s).cpu())
      del device_detail
     return torch.stack(out).numpy()
    def run(n,off=False):
     with v2.old.autocast():
      if off:
       with patch.object(model.forensic,'forward',side_effect=lambda x:x.new_zeros((*x.shape[:-1],1024))):a,l,i=model.features(B,n,ids,refs,sel,trace=True)
      else:a,l,i=model.features(B,n,ids,refs,sel,trace=True)
      return l,i,decode(a),decode(l)
    with v2.old.autocast():
     LN,info,NN,localN=run(N);RN=info['relation_delta'];records.update(NN=NN,local_N=localN)
     with np.load(archived(item,seed)) as a:
      assert np.array_equal(a['frame'],[i for i,_ in v2.targets(r)]) and np.array_equal(a['context_frames'],ids.cpu().numpy())
      gt=a['gt'].copy();assert np.array_equal(gt,np.stack([v2.core.image(mask,'L')>=128 for _,mask in v2.targets(r)]));checks={k:dict(max=float(abs(z-a[key]).max()),mean=float(abs(z-a[key]).mean()),flips=int(((z>=ex.thresholds()[str(seed),'COMPAT_C_V2'])!=(a[key]>=ex.thresholds()[str(seed),'COMPAT_C_V2'])).sum())) for k,z,key in [('final',NN,'z'),('local',localN,'local')]}
     assert max(v['max'] for v in checks.values())<1e-4,checks
     checks['self_swap']=float(abs(decode(LN+RN)-NN).max());assert checks['self_swap']==0
     if smoke:
      _,repeat,repeatZ,repeatL=run(N);checks['repeat']=float(abs(repeatZ-NN).max());assert checks['repeat']==0
     stage=[]
     def compare(label,i,z):
      t=i['trace'];tn=info['trace']
      for round_idx in [0,3]:
       for channel,c in [('space',0),('time',1),('route',2)]:
        d=(t[round_idx,...,c]-tn[round_idx,...,c]).abs()
        stage.append(dict(condition=label,round=round_idx+1,channel=channel,mean_abs=float(d.mean()),max_abs=float(d.max()),note='first target frame, all 558 queries and all 8T fixed references; self edges included identically'))
      stage.append(dict(condition=label,relation_relative_l2=float((i['relation_delta']-RN).norm()/RN.norm().clamp_min(1e-12)),logit_abs=float(abs(z-NN).mean())))
     for s in [101,202,303]:
      log("condition",seed,r["clip"],"S",s)
      perm,groups=permutation(r['clip'],s);NSinput=N[:,perm]
      assert torch.equal(NSinput.sort(1).values,N.sort(1).values)
      LS,ii,SS,locS=run(NSinput);RS=ii['relation_delta']
      records.update({f'SS_{s}':SS,f'local_S_{s}':locS,f'NS_{s}':decode(LN+RS),f'SN_{s}':decode(LS+RN)})
      assert np.array_equal(decode(LS+RS),SS)
      compare('S_'+str(s),ii,SS)
      stage.append(dict(condition='S_'+str(s),scalar_mean_abs=float((NSinput-N).abs().mean()),scalar_changed=float((NSinput!=N).float().mean()),exchanged=557,total=558))
     meanN=N.clone()
     for g in permutation(r['clip'],101)[1]:meanN[:,g]=N[:,g].mean(1,keepdim=True)
     for condition,n,off in [('M',meanN,False),('O',N,True)]:
      log('condition',seed,r['clip'],condition)
      _,ii,z,l=run(n,off);records[condition]=z;records['local_'+condition]=l;compare(condition,ii,z)
    assert np.isfinite(NN).all()
    with dest.with_suffix('.tmp').open('wb') as f:np.savez(f,**records,gt=gt,frame=[i for i,_ in v2.targets(r)],context_frames=ids.cpu().numpy())
    dest.with_suffix('.tmp').replace(dest)
   save(dest.with_suffix('.json'),dict(schema=1,checks=checks,mechanism=stage,prepare_seconds=prep,seconds=time.monotonic()-tic,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
   log('takeout',seed,r['clip'],len(ids),len(detail),time.monotonic()-tic)

def summarize(items,smoke=False):
 from research_tools.xyz_pilot import expanded_v2 as ex
 from PIL import Image
 dest=O/'smoke_results' if smoke else O;dest.mkdir(exist_ok=True)
 rows=[];transitions=[];matches=[];mechanism=[]
 for seed in [17,29]:
  cut=ex.thresholds()[str(seed),'COMPAT_C_V2'];localcut=ex.thresholds()[str(seed),'COMPAT_C_V2_local']
  for item in items:
   r=item['row'];path=O/'predictions'/str(seed)/(r['clip']+'.npz');meta=read(path.with_suffix('.json'))
   mechanism.extend(dict(seed=seed,clip=r['clip'],source=r['source'],**x) for x in meta['mechanism'])
   with np.load(path) as p:
    gt=p['gt'];local=p['local_N'];FN=gt&(local<cut);TP=gt&~FN;TN=~gt&(local<cut);curves={};cutNN=p['NN']>=cut
    arms=[k for k in p.files if k not in ['frame','context_frames','gt']]
    for arm in arms:
     z=p[arm];metrics,curve=ex.score(z,gt,cut);curves[arm]=curve
     rows.append(dict(seed=seed,scope=item['scope'],source=r['source'],clip=r['clip'],arm=arm,threshold=cut,**metrics))
     if arm=='local_N':
      old,_=ex.score(z,gt,localcut);rows.append(dict(seed=seed,scope=item['scope'],source=r['source'],clip=r['clip'],arm='local_N_historical_cut',threshold=localcut,**old))
     if arm=='NN' or arm.startswith('NS_') or arm.startswith('SS_'):
      pred=z>=cut
      transitions.append(dict(seed=seed,source=r['source'],clip=r['clip'],arm=arm,FN=int(FN.sum()),TP=int(TP.sum()),TN=int(TN.sum()),FN_recovered=int((FN&pred).sum()),TP_broken=int((TP&~pred).sum()),TN_added=int((TN&pred).sum()),edit=int(gt.sum()),background=int((~gt).sum()),NN_found=int((gt&cutNN&~pred).sum()),NN_lost=int((gt&~cutNN&pred).sum()),NN_added=int((~gt&cutNN&~pred).sum()),NN_removed=int((~gt&~cutNN&pred).sum()),FN_recovery=float((FN&pred).sum()/max(FN.sum(),1)),TP_destruction=float((TP&~pred).sum()/max(TP.sum(),1)),TN_new_FPR=float((TN&pred).sum()/max(TN.sum(),1))))
    for arm in ['NS_'+str(s) for s in [101,202,303]]+['SS_'+str(s) for s in [101,202,303]]:
     a,b=curves['NN'],curves[arm];cap=min(a[0,-1],b[0,-1]);ja=np.searchsorted(a[0],cap+1e-12,'right')-1;jb=np.searchsorted(b[0],cap+1e-12,'right')-1
     matches.append(dict(seed=seed,source=r['source'],clip=r['clip'],comparison='NN-'+arm,NN_FPR=a[0,ja],other_FPR=b[0,jb],gap=a[0,ja]-b[0,jb],NN_recall=a[1,ja],other_recall=b[1,jb]))
    if seed==17 and r['clip'] in [items[0]['row']['clip'],items[-1]['row']['clip']]:
     idx=len(gt)//2;im=ex.core.image(dict(r['frames'])[int(p['frame'][idx])],'RGB')
     gray=lambda a:np.repeat(np.clip(a[...,None]*255,0,255).astype('uint8'),3,2)
     from scipy.special import expit
     gain=np.zeros_like(im);gain[gt[idx]&cutNN[idx]&~(p['NS_101'][idx]>=cut)]=[0,255,0];gain[~gt[idx]&cutNN[idx]&~(p['NS_101'][idx]>=cut)]=[255,0,0]
     Image.fromarray(np.hstack([im,gray(gt[idx]),gray(expit(local[idx])),gray(expit(p['NN'][idx])),gray(expit(p['NS_101'][idx])),gray(expit(p['SS_101'][idx])),gain])).save(dest/(r['clip']+'.png'))
   log('score',seed,r['clip'])
 for t in transitions:
  t['NN_net_found']=t['NN_found']-t['NN_lost'];t['NN_net_background']=t['NN_added']-t['NN_removed']
  for d,n,k in [('FN','FN_recovered','FN_recovery'),('TP','TP_broken','TP_destruction'),('TN','TN_added','TN_new_FPR')]:t[k]=t[n]/t[d] if t[d] else float('nan')
 write(dest/'clips.csv',rows);write(dest/'pixel_counts.csv',transitions);write(dest/'matched_fpr.csv',matches);write(dest/'mechanism.csv',mechanism)
 # Same clip grouping as historical protocol. Average permutations within seed/source.
 cols=['AP','IoU','Dice','recall','FPR','area','fpr_0.005','recall_0.005']
 def avg(rs,keys,columns):
  groups=defaultdict(list)
  for r in rs:groups[tuple(r[k] for k in keys)].append(r)
  return [dict(zip(keys,k),**{c:float(np.nanmean([x[c] for x in v])) for c in columns}) for k,v in groups.items()]
 sources=avg(rows,['seed','scope','source','arm'],cols);write(dest/'seed_source.csv',sources)
 for r in sources:
  spl=r['arm'].split('_');r['condition']='_'.join(spl[:-1]) if spl[-1] in ['101','202','303'] else r['arm']
 src=avg(sources,['seed','scope','source','condition'],cols);src=avg(src,['scope','source','condition'],cols);write(dest/'source.csv',src)
 macro=avg(src,['condition'],cols);write(dest/'macro.csv',macro)
 changes=[];paired=[]
 for left,ref in [('NN','NS'),('NN','SS'),('SN','SS'),('NN','SN'),('local_N','local_S')]:
  # local_S seeds distinguished by suffix in raw arm; conditions normalized above.
  for scope in ['OLD_DEV','EXPANDED','COMBINED']:
   a={r['source']:r for r in src if r['condition']==left and (scope=='COMBINED' or r['scope']==scope)};b={r['source']:r for r in src if r['condition']==ref and (scope=='COMBINED' or r['scope']==scope)}
   if not b:continue
   for c in cols:
    x=np.array([a[k][c]-b[k][c] for k in sorted(a.keys()&b.keys())]);ci=np.percentile(np.random.default_rng(20261216).choice(x,(10000,len(x))).mean(1),[2.5,97.5]);loo=[np.delete(x,i).mean() for i in range(len(x))] if len(x)>1 else x
    changes.append(dict(scope=scope,comparison=left+'-'+ref,metric=c,mean=x.mean(),lo=ci[0],hi=ci[1],up=int(sum(x>0)),tie=int(sum(x==0)),down=int(sum(x<0)),loo_min=min(loo),loo_max=max(loo)))
    paired.extend(dict(scope=scope,source=k,comparison=left+'-'+ref,metric=c,diff=a[k][c]-b[k][c]) for k in sorted(a.keys()&b.keys()))
 write(dest/'paired.csv',changes);write(dest/'source_deltas.csv',paired)
 text=['# MSFCL 显式取证输入固定权重诊断','本轮核心工作为仅干预正式Noiseprint++格均值，分离局部输入与关系修正的定位作用。','实际链路为冻结A细节与块B，z=B+Wn，L=B+P_local(z)，R=P_relation(四轮状态及证据)，像素头读取[点细节,L+R]。','主比较NN−NS固定正常局部输入。全部干预为固定权重响应，不能解释为新编码器或生成机制识别。','|条件|AP|固定IoU|召回|背景FPR|预测面积|','|---|---:|---:|---:|---:|---:|']
 for r in macro:text.append('|{condition}|{AP:.5f}|{IoU:.5f}|{recall:.3%}|{FPR:.3%}|{area:.3%}|'.format(**r))
 text+=['## 主差值来源区间','|范围|比较|AP差值|95%区间|升/平/降|','|---|---|---:|---|---|']
 for r in changes:
  if r['metric']=='AP':text.append('|{scope}|{comparison}|{mean:+.6f}|[{lo:+.6f},{hi:+.6f}]|{up}/{tie}/{down}|'.format(**r))
 text+=['## 原固定阈值下像素恢复与保护（分种子、置换分别保存原始计数）','|种子|条件|局部FN分母|恢复FN|局部TP分母|破坏TP|局部TN分母|新增TN误报|','|---|---|---:|---:|---:|---:|---:|---:|']
 for seed in [17,29]:
  for arm in ['NN']+['NS_'+str(k) for k in [101,202,303]]+['SS_'+str(k) for k in [101,202,303]]:
   rs=[r for r in transitions if r['seed']==seed and r['arm']==arm]
   d={c:sum(r[c] for r in rs) for c in ['FN','FN_recovered','TP','TP_broken','TN','TN_added']}
   text.append('|'+str(seed)+'|'+arm+'|'+'|'.join(str(d[c]) for c in ['FN','FN_recovered','TP','TP_broken','TN','TN_added'])+'|')
 text+=['## 相近实际FPR（逐视频曲线配对，仅排序）','|比较|NN FPR|另条件FPR|FPR差|NN召回|另条件召回|','|---|---:|---:|---:|---:|---:|']
 mm=avg(matches,['seed','source','comparison'],['NN_FPR','other_FPR','gap','NN_recall','other_recall'])
 mm=avg(mm,['comparison'],['NN_FPR','other_FPR','gap','NN_recall','other_recall'])
 for r in mm:text.append('|{comparison}|{NN_FPR:.4%}|{other_FPR:.4%}|{gap:+.4%}|{NN_recall:.3%}|{other_recall:.3%}|'.format(**r))
 text+=['计分完全复用expanded_v2.score。逐帧正GT AP/IoU、视频、来源等权；固定阈值来自各种子历史最终校准，不在开发集调阈。局部历史阈值另列。匹配曲线仅是GT排序诊断。','像素唯一计数见pixel_counts.csv，按种子和置换分别保存，不能合并为独立像素。NN_found/lost表示相对另条件新增/丢失检出，NN_added/removed为新增/消除背景误报。FN/TP/TN由正常内部局部输出及历史最终阈值一次锁定。','S每帧同一置换，按有效面积分组保持标量集合，557/558格交换；M仅在这些组取同帧均值，右下唯一格保留；O在forensic输出处清零整个增量。候选8T身份固定，内容相关选择与参考置信度照常重算。','机制trace仅第一计分帧，保留第1/4轮全部558查询、8T参考的评分通道与选择权重变化，另报R相对L2变化。机制通道不作独立时间归因。','跨读出可能偏离训练分布，需与NN−SS、内部局部输出和背景误报共同判断。','正式资源见各预测包JSON，日志和真实退出码。没有新增主网络训练。']
 (dest/'report.md').write_text('\n'.join(text))
 save(dest/'complete.json',dict(status='SMOKE_COMPLETE' if smoke else 'COMPLETE',seconds=time.monotonic()-START))

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
 items,p=plan()
 if args.smoke:items=[min(items,key=lambda x:len(x['row']['frames']))]
 takeout(items,p,args.smoke);summarize(items,args.smoke)
if __name__=='__main__':main()
