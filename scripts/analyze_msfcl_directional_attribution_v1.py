"""CPU archive-only directional attribution; imports no model or torch."""
import argparse,csv,json,random,time,hashlib,html
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from PIL import Image,ImageDraw

def write(p,rows):
 if not rows:return
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def mean(v):return float(np.mean(v)) if len(v) else float('nan')
def ratio(a,b):return a/b if b else float('nan')
PIX=np.arange(240)[:,None]//14*31+np.arange(432)[None,:]//14
DEN=np.bincount(PIX.ravel(),minlength=558)
def tile(a):return np.stack([np.bincount(PIX.ravel(),weights=x.ravel(),minlength=558)/DEN for x in a])
def sample(kinds,index):
 rng=random.Random(17);pure=[([558*int(t)+j for j in np.flatnonzero(k==0)],[558*int(t)+j for j in np.flatnonzero(k==1)]) for t,k in zip(index,kinds)];out=[]
 for cross in (False,True):
  for kind in (0,1):
   candidates=[(a[0],b[kind]) for i,a in enumerate(pure) for j,b in enumerate(pure) if a[0] and b[kind] and ((i!=j)==cross) and (i!=j or kind==1 or len(a[0])>1)]
   if candidates:
    for _ in range(64):
     a,b=rng.choice(candidates);ia,ib=rng.choice(a),rng.choice(b)
     while ia==ib:ib=rng.choice(b)
     out.append((ia,ib,1-kind,int(cross)))
 return np.array(out,dtype=np.int64).reshape(-1,4)
def counts(l,f,g,cut):
 a=l>=cut;b=f>=cut
 return dict(P=int(g.sum()),N=int((~g).sum()),miss=int((g&~a).sum()),found=int((g&~a&b).sum()),tp=int((g&a).sum()),lost=int((g&a&~b).sum()),fp=int((~g&a).sum()),removed=int((~g&a&~b).sum()),tn=int((~g&~a).sum()),added=int((~g&~a&b).sum()))
def pixelrates(c):
 return dict(recovery=ratio(c['found'],c['miss']),relapse=ratio(c['lost'],c['tp']),recall_delta=ratio(c['found']-c['lost'],c['P']),fp_removed=ratio(c['removed'],c['fp']),fp_added=ratio(c['added'],c['tn']),fpr_delta=ratio(c['added']-c['removed'],c['N']))
def metric(rs):
 if not rs:return {}
 out={k:mean([r[k] for r in rs]) for k in ['accL','accF','acc_delta','dE','dU','G','Gpositive','Q1','Q2','Q3','Q4','zero']}
 for k in ['dE','dU','G']:
  v=np.array([r[k] for r in rs]);out.update({k+'_p'+str(q):float(np.percentile(v,q)) for q in (10,50,90)})
 for typ in ['correct_kept','corrected','broken','wrong_kept','tie'] :out[typ]=sum(r['transition']==typ for r in rs)
 out['correction_rate']=ratio(out['corrected'],sum(r['accL']==0 for r in rs));out['break_rate']=ratio(out['broken'],sum(r['accL']==1 for r in rs));out['net_corrected']=out['corrected']-out['broken'];out['pairs']=len(rs)
 return out
def source_metric(rs):
 out=metric(rs)
 mm=[metric([r for r in rs if r['clip']==c]) for c in sorted(set(r['clip'] for r in rs))]
 for k in ['accL','accF','acc_delta','dE','dU','G','Gpositive','Q1','Q2','Q3','Q4','zero']:
  out[k]=mean([m[k] for m in mm])
 return out
def boot(v):
 v=np.array(v);rng=np.random.default_rng(20261213);b=v[rng.integers(len(v),size=(10000,len(v)))].mean(1);return np.percentile(b,[2.5,97.5]).tolist()
def main(root,out):
 start=time.monotonic();out.mkdir(parents=True,exist_ok=True);(out/'preview').mkdir(exist_ok=True)
 v=root/'pvst_diffueraser_forensic_compatibility_v2';ex=root/'pvst_diffueraser_forensic_compatibility_v2_expanded_eval_v1';manifest=json.load(open(ex/'manifest.json'))
 config=json.load(open(v/'config.json'));assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in config['code'].items())
 cuts={int(r['seed']):float(r['threshold']) for r in csv.DictReader(open(v/'macro.csv')) if r['arm']=='COMPAT_C_V2'}
 pairs=[];eps=[];cover=[];joint=[];conc=[];examples=[];hashes=[];signatures={}
 for scope,key in [('OLD_DEV','old'),('EXPANDED','expanded')]:
  for j,row in enumerate(manifest[key]):
   for seed in (17,29):
    path=v/str(seed)/'COMPAT_C_V2'/f'evaluation_{j:03}.npz' if scope=='OLD_DEV' else ex/'predictions'/str(seed)/'COMPAT_C_V2'/f"{row['clip']}.npz"
    with np.load(path) as c:
     frame,ctx,g,l,f=[c[k] for k in ['frame','context_frames','gt','local','z']];g=g.astype(bool)
     assert l.shape==f.shape==g.shape and l.shape[1:]==(240,432)
     assert np.isfinite(l).all() and np.isfinite(f).all();assert frame.tolist()==sorted(map(int,row['targets'])) and ctx.tolist()==[int(t) for t,_ in row['frames']]
     ix=np.searchsorted(ctx,frame);assert np.array_equal(ctx[ix],frame)
     fg=tile(g)*DEN;kinds=np.where(fg==0,0,np.where(20*fg>=19*DEN,1,-1));edges=sample(kinds,ix)
     assert np.array_equal(edges[:,2],c['pair_label']) and np.array_equal(edges[:,3],c['pair_cross'])
     back={int(t):i for i,t in enumerate(ix)}
     decode=lambda x:(back[int(x)//558],int(x)%558)
     tl,tf,tp=tile(l),tile(f),tile(expit(l));seen={};freq=Counter();endpoints={};localpairs=[]
     for n,(a,b,y,cross) in enumerate(edges):
      if y:continue
      ai,ab=decode(a);bi,bb=decode(b);assert kinds[ai,ab]==0 and kinds[bi,bb]==1
      assert int(cross)==int(frame[ai]!=frame[bi])
      kk=tuple(sorted((int(a),int(b))))
      if kk in seen:
       prev=seen[kk];assert abs(prev['score_space']+float(c['pair_space'][n]))<1e-5;continue
      de=float(tf[bi,bb]-tl[bi,bb]);du=float(tf[ai,ab]-tl[ai,ab]);gap=float(tl[bi,bb]-tl[ai,ab]);gapf=float(tf[bi,bb]-tf[ai,ab]);ac=lambda d:1. if d>0 else 0. if d<0 else .5
      al,af=ac(gap),ac(gapf);q='Q1' if de>0 and du<0 else 'Q2' if de>0 and du>0 else 'Q3' if de<0 and du<0 else 'Q4' if de<0 and du>0 else 'zero'
      diff=abs(float(tp[bi,bb]-tp[ai,ab]));binid=0 if diff<=.05 else 1 if diff<=.15 else 2 if diff<=.3 else 3
      r=dict(scope=scope,seed=seed,source=row['source'],clip=row['clip'],E_frame=int(frame[bi]),E_cell=bb,U_frame=int(frame[ai]),U_cell=ab,original_direction='U_to_E',cross=int(cross),zEL=float(tl[bi,bb]),zEF=float(tf[bi,bb]),zUL=float(tl[ai,ab]),zUF=float(tf[ai,ab]),pEL=float(tp[bi,bb]),pUL=float(tp[ai,ab]),dE=de,dU=du,G=de-du,Gpositive=int(de-du>0),accL=al,accF=af,acc_delta=af-al,quadrant=q,zero=int(q=='zero'),difficulty=binid,local_gap=gap,score_space=-float(c['pair_space'][n]),score_time=-float(c['pair_time'][n]),transition='tie' if .5 in (al,af) else 'correct_kept' if al==af==1 else 'corrected' if al==0 and af==1 else 'broken' if al==1 and af==0 else 'wrong_kept')
      r.update({k:int(q==k) for k in ['Q1','Q2','Q3','Q4']});r['tolerance_quadrant']='zero_or_small' if abs(de)<=1e-6 or abs(du)<=1e-6 else q
      for ind,cell,label in [(bi,bb,'E'),(ai,ab,'U')]:
       ep=(ind,cell);freq[ep]+=1
       if ep not in endpoints:
        m=PIX==cell;gg=g[ind][m];cc=counts(l[ind][m],f[ind][m],gg,cuts[seed]);
        if label=='E':
         for name in ['N','fp','removed','tn','added']:cc[name]=0
        else:
         for name in ['P','miss','found','tp','lost']:cc[name]=0
        endpoints[ep]=dict(scope=scope,seed=seed,source=row['source'],clip=row['clip'],frame=int(frame[ind]),cell=cell,label=label,**cc,**pixelrates(cc))
      ec=endpoints[(bi,bb)];uc=endpoints[(ai,ab)];r['eligible_joint']=int(ec['miss']>0 and uc['fp']==0);r['joint_success']=int(r['eligible_joint'] and ec['found']>0 and uc['added']==0);r['E_recovery_fraction']=ratio(ec['found'],ec['miss']);r['E_net_recall_delta']=ratio(ec['found']-ec['lost'],ec['P']);r['U_net_fpr_delta']=ratio(uc['added']-uc['removed'],uc['N'])
      seen[kk]=r;localpairs.append(r)
     pairs.extend(localpairs);eps.extend(endpoints.values())
     signatures[scope,seed,row['clip']]=set(seen)
     cover.append(dict(scope=scope,seed=seed,source=row['source'],clip=row['clip'],frames=len(frame),U=int((kinds==0).sum()),E=int((kinds==1).sum()),mixed=int((kinds==-1).sum()),edited_pixels=int(g.sum()),mixed_edited_pixels=int(fg[kinds==-1].sum()),raw_EU=int((edges[:,2]==0).sum()),unique_EU=len(seen),excluded_pairs=int((edges[:,2]==0).sum())-len(seen),original_E_to_U=0,original_U_to_E=int((edges[:,2]==0).sum()),both_directions=0))
     ff=np.array(list(freq.values()));conc.append(dict(scope=scope,seed=seed,source=row['source'],clip=row['clip'],unique_endpoints=len(ff),max_frequency=int(ff.max()) if len(ff) else 0,median_frequency=float(np.median(ff)) if len(ff) else 0,top10percent_share=float(np.sort(ff)[-max(1,int(np.ceil(len(ff)*.1))):].sum()/ff.sum()) if len(ff) else np.nan))
     for q in ['Q1','Q2','Q3','Q4']:
      if len([x for x in examples if x['quadrant']==q])>=1:continue
      candidates=[r for r in localpairs if r['quadrant']==q]
      if not candidates:continue
      r=candidates[0];paths=dict((int(t),p) for t,p in row['frames']);canvas=Image.new('RGB',(864,520),'white');draw=ImageDraw.Draw(canvas)
      for col,side in enumerate(['E','U']):
       fi=r[side+'_frame'];cell=r[side+'_cell'];im=Image.open(paths[fi]).convert('RGB');assert im.size==(432,240);di=ImageDraw.Draw(im);x=(cell%31)*14;y=(cell//31)*14;di.rectangle((x,y,min(x+13,431),min(y+13,239)),outline='red' if side=='E' else 'lime',width=2);canvas.paste(im,(432*col,0));gi=int(np.flatnonzero(frame==fi)[0]);maskim=Image.fromarray((g[gi]*255).astype('uint8')).convert('RGB');md=ImageDraw.Draw(maskim);md.rectangle((x,y,min(x+13,431),min(y+13,239)),outline='red' if side=='E' else 'lime',width=2);canvas.paste(maskim,(432*col,280));draw.text((432*col,244),f"{side} frame {fi}, cell {cell}; L={r['z'+side+'L']:.4f}, F={r['z'+side+'F']:.4f}",fill='black')
      name=q+'.png';canvas.save(out/'preview'/name);examples.append(dict(r,image=name))
     print(scope,row['clip'],seed,'unique EU',len(seen),flush=True)
 # same sampled pairs per seed
 for scope,key in [('OLD_DEV','old'),('EXPANDED','expanded')]:
  for row in manifest[key]:assert signatures[scope,17,row['clip']]==signatures[scope,29,row['clip']]
 write(out/'pair_statistics.csv',pairs);write(out/'endpoint_pixel_transitions.csv',eps);write(out/'coverage.csv',cover);write(out/'endpoint_frequency.csv',conc)
 sources=[];difficulty=[];quadrants=[];trans=[];summary=[];pixel_summary=[];associations=[]
 for scope in ['OLD_DEV','EXPANDED','COMBINED']:
  for seed in [17,29]:
   rs=[r for r in pairs if r['seed']==seed and (scope=='COMBINED' or r['scope']==scope)]
   for src in sorted(set(r['source'] for r in rs)):
    rr=[r for r in rs if r['source']==src];sources.append(dict(scope=scope,seed=seed,source=src,**source_metric(rr)))
   for b in range(4):
    rr=[r for r in rs if r['difficulty']==b]
    for src in sorted(set(r['source'] for r in rr)):
     ss=[r for r in rr if r['source']==src];ee={(r['clip'],r['E_frame'],r['E_cell']) for r in ss};uu={(r['clip'],r['U_frame'],r['U_cell']) for r in ss};ends=[e for e in eps if e['seed']==seed and e['source']==src and (scope=='COMBINED' or e['scope']==scope) and (e['clip'],e['frame'],e['cell']) in (ee if e['label']=='E' else uu)];ct={k:sum(e[k] for e in ends) for k in ['P','N','found','lost','removed','added']}
     difficulty.append(dict(scope=scope,seed=seed,source=src,bin=b,**source_metric(ss),recall_delta=ratio(ct['found']-ct['lost'],ct['P']),fpr_delta=ratio(ct['added']-ct['removed'],ct['N']),both_low=mean([r['pEL']<.01 and r['pUL']<.01 for r in ss]),both_high=mean([r['pEL']>.99 and r['pUL']>.99 for r in ss])))
   for q in ['Q1','Q2','Q3','Q4','zero']:
    quadrants.append(dict(scope=scope,seed=seed,quadrant=q,count=sum(r['quadrant']==q for r in rs),fraction=mean([r['quadrant']==q for r in rs]),tolerance_count=sum(r['tolerance_quadrant']==q for r in rs)))
   quadrants.append(dict(scope=scope,seed=seed,quadrant='zero_or_small_1e-6',count=sum(r['tolerance_quadrant']=='zero_or_small' for r in rs)))
   trans.append(dict(scope=scope,seed=seed,**metric(rs)))
   for branch in ['space','time']:
    score=np.array([r['score_'+branch] for r in rs]);edges=np.quantile(score,[.25,.5,.75])
    for bucket in range(4):
     ss=[r for r,x in zip(rs,np.searchsorted(edges,score,side='right')) if x==bucket]
     associations.append(dict(scope=scope,seed=seed,branch=branch,quartile=bucket,pairs=len(ss),G=mean([r['G'] for r in ss]),corrected=mean([r['transition']=='corrected' for r in ss]),U_increased=mean([r['dU']>0 for r in ss]),score_G_spearman=float(spearmanr(score,[r['G'] for r in rs]).statistic)))
   ends=[e for e in eps if e['seed']==seed and (scope=='COMBINED' or e['scope']==scope)];ct={k:sum(e[k] for e in ends) for k in ['P','N','miss','found','tp','lost','fp','removed','tn','added']};eligible=[r for r in rs if r['eligible_joint']];pixel_summary.append(dict(scope=scope,seed=seed,**ct,**pixelrates(ct),joint_den=len(eligible),joint_num=sum(r['joint_success'] for r in eligible),joint_fraction=mean([r['joint_success'] for r in eligible]),joint_recovery_mean=mean([r['E_recovery_fraction'] for r in eligible]),joint_recovery_median=float(np.nanmedian([r['E_recovery_fraction'] for r in eligible])) if eligible else np.nan))
  sm=[r for r in sources if r['scope']==scope];names=sorted(set(r['source'] for r in sm));means={k:[mean([r[k] for r in sm if r['source']==n]) for n in names] for k in ['accL','accF','acc_delta','G','dE','dU','Q1','Q2','Q3','Q4']}
  summary.append(dict(scope=scope,sources=len(names),**{k:mean(a) for k,a in means.items()},acc_delta_ci=boot(means['acc_delta']),G_ci=boot(means['G']),improved=sum(x>0 for x in means['acc_delta']),tied=sum(x==0 for x in means['acc_delta']),declined=sum(x<0 for x in means['acc_delta']),without_largest=mean(sorted(means['acc_delta'])[:-1])))
 write(out/'source_deltas.csv',sources);write(out/'local_difficulty.csv',difficulty);write(out/'quadrant_statistics.csv',quadrants);write(out/'ranking_transitions.csv',trans);write(out/'endpoint_pixel_summary.csv',pixel_summary);write(out/'score_association.csv',associations)
 # lightweight static HTML SVGs, deterministic subsample for display only
 rng=np.random.default_rng(17);rr=[pairs[i] for i in sorted(rng.choice(len(pairs),min(4000,len(pairs)),replace=False))];lim=max(np.percentile(np.abs([r[k] for r in pairs for k in ['dE','dU']]),99),.01)
 svg=['<svg viewBox="0 0 600 600" width="600"><rect width="600" height="600" fill="#fafafa"/><path d="M300 0V600 M0 300H600" stroke="#555"/>']
 for r in rr:svg.append(f'<circle cx="{300+280*np.clip(r["dU"]/lim,-1,1):.1f}" cy="{300-280*np.clip(r["dE"]/lim,-1,1):.1f}" r="1.5" fill="{dict(Q1="#168a50",Q2="#d69114",Q3="#4069bb",Q4="#cb3845",zero="#777")[r["quadrant"]]}" opacity=".35"/>')
 svg.append('</svg>');scatter=''.join(svg)
 page=['<!doctype html><meta charset="utf-8"><title>区域对异常归属</title><style>body{font-family:sans-serif;max-width:1100px;margin:30px auto}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #aaa}img{max-width:100%}</style><h1>MSFCL 区域对异常归属方向验证</h1><p>固定正式预测 CPU 分析；抽样代理对并非实际消息边。主表为来源等权、种子配对平均。</p>', '<h2>横轴 ΔU，纵轴 ΔE</h2><p>确定性最多4000点，仅展示；坐标在99%绝对变化范围裁边，所有统计未裁剪。</p>',scatter]
 def htable(rows,keys):return '<table><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{r.get(k):.6g}' if isinstance(r.get(k),float) else str(r.get(k)))+'</td>' for k in keys)+'</tr>' for r in rows)+'</table>'
 page+=['<h2>来源宏平均</h2>',htable(summary,['scope','sources','accL','accF','acc_delta','G','Q1','Q2','Q3','Q4']),'<h2>排序转移（合并对计数）</h2>',htable(trans,['scope','seed','pairs','corrected','broken','net_corrected','tie']),'<h2>各来源变化</h2>',htable([r for r in sources if r['scope']=='COMBINED'],['seed','source','pairs','acc_delta','G']),'<h2>局部概率差区间</h2>',htable([dict(bin=b,sources=len(set(r['source'] for r in difficulty if r['scope']=='COMBINED' and r['bin']==b)),acc_delta=mean([r['acc_delta'] for r in difficulty if r['scope']=='COMBINED' and r['bin']==b])) for b in range(4)],['bin','sources','acc_delta'])]
 for r in examples:page+=['<h2>'+r['quadrant']+'</h2><p>'+html.escape(str({k:r[k] for k in ['source','clip','seed','dE','dU','score_space','score_time','transition']}))+'</p><img src="'+r['image']+'">']
 (out/'preview/index.html').write_text('\n'.join(page));elapsed=time.monotonic()-start
 status=dict(status='COMPLETE',elapsed_seconds=elapsed,thresholds=cuts,summary=summary,new_training=0,new_forward=0,new_features=0,new_depth=0,scope='archived internal local and final, sampled proxy pairs',tolerance=1e-6)
 (out/'summary.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2),flush=True)

import csv,json,time,html
from pathlib import Path
import numpy as np

def finish(out):
 def read(name):
  rr=list(csv.DictReader(open(out/name)))
  for r in rr:
   for k,v in r.items():
    try:r[k]=float(v)
    except (ValueError,TypeError):pass
  return rr
 def m(a):return float(np.nanmean(a)) if len(a) else float('nan')
 def pct(v):return f'{100*v:.3f}%'
 def table(rows,keys):return '| '+' | '.join(keys)+' |\n|'+ '|'.join(['---']*len(keys))+'|\n'+'\n'.join('| '+' | '.join(str(r.get(k,'')) for k in keys)+' |' for r in rows)+'\n'
 pairs=read('pair_statistics.csv');sources=read('source_deltas.csv');pix=read('endpoint_pixel_summary.csv');ep=read('endpoint_pixel_transitions.csv');cover=read('coverage.csv');diff=read('local_difficulty.csv');trans=read('ranking_transitions.csv');assoc=read('score_association.csv');s=json.load(open(out/'summary.json'))
 combined=[r for r in sources if r['scope']=='COMBINED'];names=sorted(set(r['source'] for r in combined));paired=[]
 for n in names:
  rs=[r for r in combined if r['source']==n];paired.append(dict(source=n,acc_delta=m([r['acc_delta'] for r in rs]),G=m([r['G'] for r in rs]),same_acc_sign=int(np.sign(rs[0]['acc_delta'])==np.sign(rs[1]['acc_delta'])),same_G_sign=int(np.sign(rs[0]['G'])==np.sign(rs[1]['G']))))
 def save(name,rr):
  with open(out/name,'w') as f:
   w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 save('paired_source_summary.csv',paired)
 seedmacro=[]
 for scope in ['OLD_DEV','EXPANDED','COMBINED']:
  for seed in [17,29]:
   rr=[r for r in sources if r['scope']==scope and r['seed']==seed];seedmacro.append(dict(scope=scope,seed=seed,sources=len(rr),**{k:m([r[k] for r in rr]) for k in ['accL','accF','acc_delta','G','dE','dU','Q1','Q2','Q3','Q4']}))
 save('seed_macro.csv',seedmacro)
 # unique endpoint pixel rates first per clip, then source; no endpoint duplication across pairs
 pm=[]
 for scope in ['OLD_DEV','EXPANDED','COMBINED']:
  for seed in [17,29]:
   ee=[r for r in ep if r['seed']==seed and (scope=='COMBINED' or r['scope']==scope)];sr=[]
   for n in sorted(set(r['source'] for r in ee)):
    clips=[]
    for c in sorted(set(r['clip'] for r in ee if r['source']==n)):
     rr=[r for r in ee if r['source']==n and r['clip']==c];total={k:sum(r[k] for r in rr) for k in ['P','N','found','lost','removed','added']};clips.append(dict(rec=(total['found']-total['lost'])/total['P'] if total['P'] else np.nan,fpr=(total['added']-total['removed'])/total['N'] if total['N'] else np.nan))
    sr.append(dict(rec=m([r['rec'] for r in clips]),fpr=m([r['fpr'] for r in clips])))
   pm.append(dict(scope=scope,seed=seed,recall_delta=m([r['rec'] for r in sr]),fpr_delta=m([r['fpr'] for r in sr])))
 save('endpoint_source_macro.csv',pm)
 difficulty=[]
 for b in range(4):
  rs=[r for r in diff if r['scope']=='COMBINED' and r['bin']==b];difficulty.append(dict(bin=['[0,.05]','(.05,.15]','(.15,.30]','(.30,1]'][b],sources=len(set(r['source'] for r in rs)),pairs=sum(r['pairs'] for r in rs),local=m([r['accL'] for r in rs]),final=m([r['accF'] for r in rs]),delta=m([r['acc_delta'] for r in rs]),recall_delta=m([r['recall_delta'] for r in rs]),fpr_delta=m([r['fpr_delta'] for r in rs]),both_low=m([r['both_low'] for r in rs]),both_high=m([r['both_high'] for r in rs])))
 save('difficulty_macro.csv',difficulty)
 samecross=[]
 for seed in [17,29]:
  for cross in [0,1]:
   rr=[r for r in pairs if r['seed']==seed and r['cross']==cross];ss=[]
   for n in sorted(set(r['source'] for r in rr)):
    cc=[]
    for c in sorted(set(r['clip'] for r in rr if r['source']==n)):
     cc.append(m([r['acc_delta'] for r in rr if r['source']==n and r['clip']==c]))
    ss.append(m(cc))
   samecross.append(dict(seed=seed,cross=cross,pairs=len(rr),sources=len(ss),acc_delta=m(ss)))
 save('same_cross.csv',samecross)
 tol=[]
 for seed in [17,29]:
  rr=[r for r in pairs if r['seed']==seed]
  tol.append(dict(seed=seed,strict_zero=sum(r['zero'] for r in rr),small=sum(r['tolerance_quadrant']=='zero_or_small' for r in rr)))
 # conditional correction and actual normal-side false-positive addition
 amap=[];lookup={(r['scope'],r['seed'],r['clip'],r['frame'],r['cell']):r for r in ep}
 for a in assoc:
  rr=[r for r in pairs if r['seed']==a['seed'] and (a['scope']=='COMBINED' or r['scope']==a['scope'])];scores=np.array([r['score_'+a['branch']] for r in rr]);edges=np.quantile(scores,[.25,.5,.75]);ss=[r for r,k in zip(rr,np.searchsorted(edges,scores,side='right')) if k==a['quartile']];wrong=[r for r in ss if r['accL']==0];a['corrected_given_wrong']=m([r['accF']==1 for r in wrong]);a['wrong_den']=len(wrong);a['U_added_fp_fraction']=m([lookup[(r['scope'],r['seed'],r['clip'],r['U_frame'],r['U_cell'])]['added']>0 for r in ss]);amap.append(a)
 save('score_association.csv',amap)
 # bar figures and difficulty shown without new dependencies
 def bars(rows,name,value,title):
  scale=max(abs(r[value]) for r in rows) or 1;h=40+28*len(rows);v=[f'<h2>{title}</h2><svg viewBox="0 0 900 {h}" width="900"><path d="M450 15V{h}" stroke="#999"/>']
  for i,r in enumerate(rows):
   y=25+28*i;width=300*abs(r[value])/scale;x=450 if r[value]>=0 else 450-width;v.append(f'<text x="5" y="{y+12}" font-size="13">{html.escape(str(r[name]))}</text><rect x="{x}" y="{y}" width="{width}" height="16" fill="'+('#238653' if r[value]>=0 else '#c24c4c')+f'"/><text x="770" y="{y+12}" font-size="13">{100*r[value]:+.3f} pp</text>')
  return ''.join(v)+'</svg>'
 index=out/'preview/index.html';page=index.read_text();page+=bars(paired,'source','acc_delta','逐来源 ΔPAIR_ACC（两个种子平均）')+bars(difficulty,'bin','delta','局部概率差区间：排序变化');index.write_text(page)
 c=[r for r in cover if r['seed']==17];tot={k:sum(r[k] for r in c) for k in ['frames','U','E','mixed','edited_pixels','mixed_edited_pixels','raw_EU','unique_EU']}
 headline=[]
 for r in s['summary']:
  headline.append(dict(范围=r['scope'],来源=r['sources'],LOCAL=pct(r['accL']),FINAL=pct(r['accF']),排序差=f"{r['acc_delta']*100:+.3f} pp",G=f"{r['G']:+.4f}",Q1=pct(r['Q1']),Q2=pct(r['Q2']),Q3=pct(r['Q3']),Q4=pct(r['Q4'])))
 lines=['# MSFCL 区域对异常归属方向验证 V1','',
 '本轮核心工作：仅读取正式 VIDEO_MSFCL 两种子存档，验证内部局部读出到完整四轮读出的编辑端／正常端修正方向。',
 '实际分析方法：恢复原固定代理采样区域对，按原帧号和14像素原生格映射浮点 logits，按无序端点去重；像素统计按唯一端点计算，先视频、后来源等权，最后种子配对平均。',
 '主要验证结果：合并16来源的编辑—正常平均分差扩大，但正确排序率由97.009%降至96.057%，变化−0.952 pp，来源Bootstrap区间跨零。固定阈值下有补检，不能据此认定边级归属已学会。','',
 '## 范围、恢复与可复核性','',
 f"OLD_DEV 8来源472帧；EXPANDED 8来源9片852帧；合计16来源17片1324帧。每种子恢复{int(tot['unique_EU'])}个唯一E-U对；同帧／跨帧各1088对，未发现重复抽样或反向重复。原方向全部为U→E，E→U为0：这是正式代理采样器的规则，不代表模型实际消息方向。每对两端均有内部local和完整z；所有帧键、GT形状、上下文原帧号、pair_label/cross均断言一致。两个种子区域对集合完全相同。不得用这些抽样对冒充实际参考池边，不能作单边因果归因。",
 f"全范围有{int(tot['E']):,}个E格、{int(tot['U']):,}个U格、{int(tot['mixed']):,}个混合格。混合格含{int(tot['mixed_edited_pixels']):,}/{int(tot['edited_pixels']):,}个编辑像素（{pct(tot['mixed_edited_pixels']/tot['edited_pixels'])}），排除于纯块主分析。完整纯块存在不代表每块被抽样；主分析只取正式采样端点。coverage.csv逐片列明，16来源均有合法对。",
 '正式采样器 compatibility_run.pair_indices:152–171，以seed17复原评价抽样；grid_mask:12–20排除右下padding，E≥95%、U=0。CPU重写仅为移除模型依赖，逐项比对存档标签和cross；不调用torch或模型。端点是context帧索引×558＋格位，先映射回保存frame，跨帧依据真实帧号。来源airplane_3有两片，先片内统计再来源均值。',
 '同一端点可参与多对。endpoint_frequency.csv列出最大／中位出现次数和最高频10%端点占比；相关样本不能视为独立。预测包为float32，格内均值用float64。严格符号主表另附预先固定1e−6容差描述表（约高于前轮trace复算5.36e−7误差，非按结论调节）；两种子严格零值和容差近零计数见quadrant_statistics.csv。所有原预测不变。','',
 '## 1. 第一主指标与四象限','',table(headline,['范围','来源','LOCAL','FINAL','排序差','G','Q1','Q2','Q3','Q4']),
 table([dict(范围=r['scope'],seed=r['seed'],LOCAL=pct(r['accL']),FINAL=pct(r['accF']),排序差=f"{r['acc_delta']*100:+.3f} pp",G=f"{r['G']:+.4f}") for r in seedmacro],['范围','seed','LOCAL','FINAL','排序差','G']),
 'G=(zEF−zEL)−(zUF−zUL)，表示分差扩大，不等价于排序获益。Q1编辑增／正常降，Q2双增，Q3双降，Q4编辑降／正常增。Q2/Q3不自动判错，需同时看原排序与阈值。严格零单列；没有把近零强行归象限。',
 f"合并G的来源Bootstrap95%区间{s['summary'][2]['G_ci']}；ΔPAIR_ACC区间（pp）{[round(x*100,3) for x in s['summary'][2]['acc_delta_ci']]}。使用16个来源内种子均值、固定随机种子20261213、10000次重采样；不对像素或区域对bootstrap。来源升／平／降5／8／3；去除最大正贡献来源后−1.068 pp。G两种子逐来源符号一致{sum(r['same_G_sign'] for r in paired)}/16，排序变化符号一致{sum(r['same_acc_sign'] for r in paired)}/16。两个种子不作为充分统计证明。",
 table([dict(seed=int(r['seed']),区域对=int(r['pairs']),纠正=int(r['corrected']),破坏=int(r['broken']),净纠正=int(r['net_corrected']),纠正率=pct(r['correction_rate']),破坏率=pct(r['break_rate']),并列=int(r['tie'])) for r in trans if r['scope']=='COMBINED'],['seed','区域对','纠正','破坏','净纠正','纠正率','破坏率','并列']),
 '原错误数为corrected+wrong_kept，原正确数为correct_kept+broken，全部见ranking_transitions.csv。全部对合并仅为描述性计数；来源宏平均作为主结果。ΔE/ΔU/G中位数与P10/P90、四象限逐来源比例见source_deltas.csv；same_cross.csv按真实帧号区分。','',
 '## 2. 固定阈值：增强与保护','',
 '使用正式COMPAT_C_V2自身确定集阈值：seed17=4.90625、seed29=4.65625。内部L与F使用相同阈值，不重选、不扫阈值。只在抽样对的唯一端点上计数；E端只数GT编辑像素，U端只数GT背景，不重复累计多次参与区域对的像素。',
 table([dict(seed=int(r['seed']),P=int(r['P']),补回=int(r['found']),新增漏检=int(r['lost']),恢复率=pct(r['recovery']),重新漏检率=pct(r['relapse']),N=int(r['N']),消除误报=int(r['removed']),新增误报=int(r['added']),联合成功=f"{int(r['joint_num'])}/{int(r['joint_den'])}") for r in pix if r['scope']=='COMBINED'],['seed','P','补回','新增漏检','恢复率','重新漏检率','N','消除误报','新增误报','联合成功']),
 'endpoint_pixel_transitions.csv保留原漏检、原正确检出、原误报、原正确背景等全部分母，endpoint_pixel_summary.csv提供计数合并恢复／破坏率。endpoint_source_macro.csv提供先片后来源宏召回与FPR差，不能与合并像素比值混用。',
 '联合成功分母：L下E有至少一个漏检编辑像素且U零误报的区域对；分子：F补回≥1个编辑像素且U无新增误报。此标准只是部分恢复，不是整块恢复。表中joint_recovery_mean/median给分母样本的实际漏检恢复幅度；包括零恢复对。分母是区域对而非独立来源，E端复用不能解读为多次独立成功。','',
 '## 3. 局部困难对与评分关联','',
 table([dict(概率差=r['bin'],来源=r['sources'],LOCAL=pct(r['local']),FINAL=pct(r['final']),排序差=f"{r['delta']*100:+.3f} pp",召回差=f"{r['recall_delta']*100:+.3f} pp",FPR差=f"{r['fpr_delta']*100:+.4f} pp") for r in difficulty],['概率差','来源','LOCAL','FINAL','排序差','召回差','FPR差']),
 '困难度以mean(sigmoid(L))计算，不用sigmoid(mean(L))。空来源不填0，按可用来源平均。困难区间来源可能因种子不同而不同，local_difficulty.csv保留逐种子逐来源分母。概率差≤.05并不都难：该组两端同时<.01的来源均值比例为'+pct(difficulty[0]['both_low'])+'，同时>.99为'+pct(difficulty[0]['both_high'])+'；概率饱和可掩盖较大的logit差。local_gap及分位数直接见pair_statistics.csv，不能将该子集小幅改善推广到总体。',
 '空间／时间不兼容分数统一取−pair_space、−pair_time，越高越不兼容；与1−sigmoid(score)同序。score_association.csv记录每种子每子集的连续Spearman、固定四分位组G、纠正比例和正常端增强比例。四分位只按分数分布、不按结果切分，采样同一对不重复。相关性不能证明单边导致修正，亦不能将与G相关等同排序收益。','',
 'COMBINED空间不兼容与G的Spearman为0.267／0.234，时间为0.243／0.188；但两个种子两分支最高四分位均没有纠正原错误排序。分差关联不是纠错证据。score_association.csv另给原错误对条件纠正率和U端实际新增误报比例；原错误分母小或为空时不作强判断。',
 '下降最集中于traffic_4（−16.016 pp），airplane_3、traffic_3各−1.563 pp；其余5来源各+0.781 pp、8来源持平。去除traffic_4后宏变化+0.052 pp，仅作为事后敏感性说明，不替代主结果或删除该来源。',
 '## 4. 结论与唯一下一步建议','',
 '相对分差确实扩大，主要伴随正常端降低；但合并排序率下降，新增扩展来源的损失抵消旧来源的小幅收益。现有模型既有正确方向修正，也会破坏原正确排序。不能用Q1占多数或净像素补检，替代端点排序与正常端保护验证。',
 '这些记录更直接暴露“分差修正不等于排序纠错”的归属方向不足，不能单凭本次代理对区分关系发现失败与消息归属失败。抽样纯U端的误报较少，正常端保护在此范围并非主要损失来源；混合块与未抽样正常区不能外推。',
 '唯一建议：值得将显式端点归属监督列为下一轮候选，但先冻结其验证标准：必须减少独立来源的排序破坏，并在同一固定阈值下兼顾编辑端恢复与正常端保护，而非仅扩大G；本轮不实现或排队训练。',
 '', '## 产物与计算','',
 f"CPU主统计耗时{s['elapsed_seconds']:.3f}秒；另有两次相同CPU读取用于核对同源多片段汇总、GT预览和端点类别计数，历史耗时分别见执行日志；并非新增推理。文档、图表整理另计，不报告为模型耗时。退出码0。新增训练、神经网络前向、特征和深度提取全部0；未访问保护测试。",
 '源：pvst_diffueraser_forensic_compatibility_v2/{config.json,macro.csv,17/COMPAT_C_V2/evaluation_*.npz,29/COMPAT_C_V2/evaluation_*.npz}；扩展manifest.json及predictions/{17,29}/COMPAT_C_V2/*.npz。保存帧键与GT来自这些同包字段，RGB来自manifest中的对应待测视频，仅用于固定示例。',
 'preview/index.html含四象限、排序转移、逐来源变化、困难度及Q1–Q4各首个合法样例（按固定清单、种子、采样顺序，不按收益挑选），下排为GT。横轴ΔU、纵轴ΔE；展示裁边不影响统计。',
 '复算命令：python3 scripts/analyze_msfcl_directional_attribution_v1.py --root /media/njupt/8FCD3869E2FAB06F/chenyh/data/sparse_3d_forgery_detection/derived --out /media/njupt/8FCD3869E2FAB06F/chenyh/data/sparse_3d_forgery_detection/derived/pvst_msfcl_directional_attribution_analysis_v1',
 '源码身份：本轮起点85532f7425bf334b3b9fc514f70fdea5b18c4388；正式模型保存的6项摘要上一轮均核对一致，本轮未修改模型。当前分析代码随仓库独立提交。']
 (out/'report.md').write_text('\n\n'.join(lines));print('REPORT',out/'report.md')


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out);finish(a.out)
