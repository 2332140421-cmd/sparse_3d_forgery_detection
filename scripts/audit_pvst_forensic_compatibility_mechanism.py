"""CPU-only V2 mechanism audit of frozen prediction packets."""
import argparse
import csv
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from research_tools.xyz_pilot.compatibility_run import pair_indices
from research_tools.xyz_pilot.compatibility_model import grid_mask

SCOPE=('OLD_DEV','EXPANDED','COMBINED')
SEEDS=(17,29)
BINS=np.array([-np.inf,0,2,3,4,4.5,5,5.5,6,8,np.inf])
KEYS=('found','lost','both_tp','both_fn','removed','added','both_tn','both_fp')
REGIONS=('interior','inner_boundary','outer_background','far_background')
OUTCOMES=('recovered','still_missed','suppressed','new_false_positive','kept_background')
PIXEL_BLOCK=np.arange(240)[:,None]//14*31+np.arange(432)[None,:]//14
DEN=np.bincount(PIXEL_BLOCK.ravel(),minlength=558)


def csv_read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write(path,rows):
    with path.open('w') as f:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def tiles(p):
    return np.stack([np.bincount(PIXEL_BLOCK.ravel(),weights=x.ravel(),minlength=558)/DEN for x in p])


def transition(a,b,g):
    return (g&~a&b,g&a&~b,g&a&b,g&~a&~b,~g&a&~b,~g&~a&b,~g&~a&~b,~g&a&b)


def strata(g):
    di=distance_transform_edt(np.pad(g,1))[1:-1,1:-1] if g.any() else np.zeros(g.shape)
    do=distance_transform_edt(~g) if g.any() else np.full(g.shape,np.inf)
    return (g&(di>7),g&(di<=7),~g&(do<=7),~g&(do>7))


def ratio(a,b):
    return a/b if b else np.nan


def mean(arr):
    vals=[x for x in arr if np.isfinite(x)]
    return float(np.mean(vals)) if vals else np.nan


def pair_statistics(samples):
    out=[]
    for scope in SCOPE:
        for seed in SEEDS:
            for branch in ('space','time'):
                for cross in ('all','same','cross'):
                    by=defaultdict(list)
                    for s,t,n,conf,y,c,sc in samples:
                        if (s!=scope and scope!='COMBINED') or t!=seed:continue
                        v=np.ones(len(y),bool) if cross=='all' else c==int(cross=='cross')
                        if v.any():by[n].append((conf[v],y[v],sc[branch][v]))
                    xs={}
                    for n,rs in by.items():
                        ps,y,z=(np.concatenate(x) for x in zip(*rs))
                        lo,hi=np.sort(ps,axis=1).T
                        features=np.stack((lo,hi,hi-lo,lo*hi),1)
                        xs[n]=(features,y,z)
                    for n,(x,y,z) in xs.items():
                        others=[v for k,v in xs.items() if k!=n]
                        if not others:continue
                        fit,labels,score=(np.concatenate(a) for a in zip(*others))
                        if len(np.unique(labels))<2:continue
                        predictions={'P1':x[:,1],'P2':1-(1-x[:,0])*(1-x[:,1]),'C':expit(z)}
                        for name,xx,val in (('P3',fit,x),('P4',np.c_[fit,score],np.c_[x,z])):
                            lr=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
                            predictions[name]=lr.fit(xx,labels).predict_proba(val)[:,1]
                        for method,pred in predictions.items():
                            binary=len(np.unique(y))==2
                            out.append(dict(scope=scope,seed=seed,branch=branch,edge_scope=cross,source=n,method=method,
                                       positive=int(y.sum()),negative=int((~y).sum()),
                                       AUROC=roc_auc_score(y,pred) if binary else np.nan,
                                       AP=average_precision_score(y,pred) if binary else np.nan,
                                       brier=brier_score_loss(y,pred)))
    return out


def metrics(row):
    g=sum(row[k] for k in KEYS[:4]);bg=sum(row[k] for k in KEYS[4:])
    a=row['lost']+row['both_tp'];b=row['found']+row['both_tp']
    fa=row['removed']+row['both_fp'];fb=row['added']+row['both_fp']
    return {**row,'net_found':b-a,'delta_recall':ratio(b-a,g),'delta_fpr':ratio(fb-fa,bg),
            'a_recall':ratio(a,g),'b_recall':ratio(b,g),'a_fpr':ratio(fa,bg),'b_fpr':ratio(fb,bg),
            'a_area':ratio(a+fa,g+bg),'b_area':ratio(b+fb,g+bg)}


def article(path,examples):
    page=['<!doctype html><meta charset="utf-8"><title>PVST V2 定位机制</title>',
          '<style>body{font:16px sans-serif;max-width:1200px;margin:auto} article{margin:2em 0} img{width:100%}</style>',
          '<h1>PVST V2 既有预测的定位变化</h1>',
          '<p>原论文固定追踪帧优先保留。另按种子 17 同权重、固定最终阈值的逐帧前景净召回排序，选最大、最小及最接近零的非空编辑帧。RGB 与预测片段来自存档。</p>',
          '<p>每图上排依次为 RGB、GT、独立 LOCAL 概率、内部 local 概率、最终概率。下排为找回（绿）与丢失（红）、新增误报（橙）与消除误报（蓝）、空间证据、时间证据、参考支持。灰度统一为 0–1。</p>']
    for i,(label,rec) in enumerate(examples):
        rgb,g,a,b,c,ev,thr,description=rec
        def gray(x):return np.repeat((np.clip(x,0,1)*255).astype(np.uint8)[...,None],3,axis=-1)
        change=transition(b>=thr,c>=thr,g)
        gains=np.zeros_like(rgb);fps=np.zeros_like(rgb)
        gains[change[0]]=[40,215,90];gains[change[1]]=[230,55,55]
        fps[change[4]]=[65,155,245];fps[change[5]]=[255,153,40]
        top=np.concatenate([rgb,gray(g),gray(expit(a)),gray(expit(b)),gray(expit(c))],1)
        bottom=np.concatenate([gains,fps,*[gray(ev[PIXEL_BLOCK,j]) for j in range(3)]],1)
        Image.fromarray(np.concatenate([top,bottom],0)).save(path/f'{i:02}.png')
        page.append(f'<article><h2>{html.escape(label)} · {html.escape(description)}</h2><img src="{i:02}.png"></article>')
    (path/'index.html').write_text('\n'.join(page))


def run(root,out):
    start=time.monotonic()
    torch.set_num_threads(2)
    v=root/'pvst_diffueraser_forensic_compatibility_v2'
    e=root/'pvst_diffueraser_forensic_compatibility_v2_expanded_eval_v1'
    p=json.loads((e/'manifest.json').read_text())
    config=json.loads((v/'config.json').read_text())
    assert all(sha(Path(f))==h for f,h in config['code'].items())
    cuts={(int(r['seed']),r['arm']):float(r['threshold']) for r in csv_read(v/'macro.csv') if r['seed'] in ('17','29')}
    pixels=[];regions=[];evidence=[];samples=[];coverage=[]
    best={};fixed=[]
    for scope,rows in zip(SCOPE, (p['old'],p['expanded'])):
        for j,row in enumerate(rows):
            for seed in SEEDS:
                def path(arm):
                    return v/str(seed)/arm/f'evaluation_{j:03}.npz' if scope=='OLD_DEV' else e/'predictions'/str(seed)/arm/f"{row['clip']}.npz"
                with np.load(path('LOCAL_V2')) as q,np.load(path('COMPAT_C_V2')) as c:
                    assert all(np.array_equal(q[k],c[k]) for k in ('frame','gt'))
                    frame,ctx,g,a,b,z,ev=(c[k] for k in ('frame','context_frames','gt','z','local','z','evidence'))
                    a=q['z']
                    assert list(frame)==sorted(map(int,row['targets']))
                    assert ctx.tolist()==[i for i,_ in row['frames']]
                    assert ev.shape==(len(frame),558,3) and all(np.isfinite(v).all() for v in (a,b,z,ev))
                    index=np.searchsorted(ctx,frame)
                    assert np.array_equal(ctx[index],frame)
                    left,right,y0,cross=pair_indices(torch.from_numpy(g),torch.from_numpy(index),17).numpy().T
                    assert np.array_equal(y0,c['pair_label']) and np.array_equal(cross,c['pair_cross'])
                    pi=tiles(expit(b))
                    back={t:i for i,t in enumerate(index)}
                    def decode(ix):return np.array([back[t] for t in ix//558]),ix%558
                    li,lj=decode(left);ri,rj=decode(right)
                    probs=np.stack((pi[li,lj],pi[ri,rj]),1)
                    y=(y0==0)
                    scores={k:-c[f'pair_{k}'] for k in ('space','time')}
                    assert all(len(x)==len(y) for x in scores.values())
                    samples.append((scope,seed,row['source'],probs,y,cross,scores))
                    pure=grid_mask(torch.from_numpy(g)).numpy()
                    overlaps=0;diff=[];trace_replay=np.nan
                    if 'trace' in c:
                        qr={int(x):i for i,x in enumerate(c['query'])}
                        rr={int(x):i for i,x in enumerate(c['ref'])}
                        trace=c['trace'][-1]
                        weights=trace[...,2]*c['confidence'][None,:]*(c['query'][:,None]!=c['ref'])
                        support=weights.sum(1)
                        recon=(weights[...,None]*(1-trace[...,:2])).sum(1)/support[:,None].clip(1e-6)
                        trace_replay=float(np.max(np.abs(np.c_[recon,support]-ev[0])))
                        for k,(x1,x2) in enumerate(zip(left,right)):
                            if x1 not in qr or x2 not in rr:x1,x2=x2,x1
                            if x1 in qr and x2 in rr:
                                overlaps+=1
                                diff.extend([abs(expit(scores[name][k])-(1-trace[qr[x1],rr[x2],h]))
                                             for h,name in enumerate(('space','time'))])
                    key=dict(scope=scope,seed=seed,source=row['source'],clip=row['clip'])
                    coverage.append(dict(**key,frames=len(g),sampled_frames=len(set(li)|set(ri)),u_blocks=int((pure==0).sum()),
                        e_blocks=int((pure==1).sum()),mixed=int((pure==-1).sum()),
                        uu_same=int(((~y)&(cross==0)).sum()),eu_same=int((y&(cross==0)).sum()),
                        uu_cross=int(((~y)&(cross==1)).sum()),eu_cross=int((y&(cross==1)).sum()),
                        trace_overlaps=overlaps,trace_evidence_max_abs=trace_replay,trace_max_abs=max(diff,default=np.nan)))
                    assert not diff or max(diff)<.06
                    t=cuts[seed,'COMPAT_C_V2'];ta=cuts[seed,'LOCAL_V2']
                    for idx,fi in enumerate(frame):
                        mask=g[idx]; bl=b[idx]; final=z[idx]; independent=a[idx]
                        changes=transition(bl>=t,final>=t,mask)
                        framekey=dict(**key,frame=int(fi))
                        for kind,old,thr in [('independent',independent,ta),('within',bl,t)]:
                            p0=old>=thr;p1=final>=t
                            tc=transition(p0,p1,mask)
                            counts=dict(zip(KEYS,[int(x.sum()) for x in tc]))
                            union_a=int((mask|p0).sum());union_b=int((mask|p1).sum())
                            pixels.append(dict(**framekey,comparison=kind,**counts,
                                a_iou=ratio(counts['lost']+counts['both_tp'],union_a) if mask.any() else np.nan,
                                b_iou=ratio(counts['found']+counts['both_tp'],union_b) if mask.any() else np.nan,
                                a_dice=ratio(2*(counts['lost']+counts['both_tp']),int(mask.sum()+p0.sum())) if mask.any() else np.nan,
                                b_dice=ratio(2*(counts['found']+counts['both_tp']),int(mask.sum()+p1.sum())) if mask.any() else np.nan))
                            ps,qs=expit(old),expit(final)
                            for region,area in zip(REGIONS,strata(mask)):
                                regions.append(dict(**framekey,comparison=kind,region=region,n=int(area.sum()),
                                    old_score=float(ps[area].sum()),new_score=float(qs[area].sum()),
                                    old_n=int((p0&area).sum()),new_n=int((p1&area).sum()),
                                    found=int((area&~p0&p1).sum()),lost=int((area&p0&~p1).sum())))
                        codes=np.digitize(bl,BINS)-1
                        evpixel=ev[idx][PIXEL_BLOCK]
                        for label,area in zip(OUTCOMES,(changes[0],changes[3],changes[1],changes[5],changes[6])):
                            for k in np.unique(codes[area]):
                                subset=area&(codes==k)
                                vals=evpixel[subset]
                                evidence.append(dict(**framekey,outcome=label,bin=int(k),n=len(vals),
                                    space=float(vals[:,0].sum()),time=float(vals[:,1].sum()),support=float(vals[:,2].sum()),
                                    time_dominant=int(((vals[:,0]<.5)&(vals[:,1]>=.5)).sum())))
                        if seed==17 and mask.any():
                            diffmask=(int(changes[0].sum())-int(changes[1].sum()))/mask.sum()
                            candidates=[('改善',diffmask),('退化',-diffmask),('基本不变',-abs(diffmask))]
                            select=[(k,h) for k,h in candidates if h>best.get(k,(-np.inf,))[0]]
                            if select or ('query' in c and idx==0):
                                rgbp=dict(row['frames'])[int(fi)]
                                with Image.open(rgbp) as im:rgb=np.array(im.convert('RGB'))
                                entry=(rgb,mask.copy(),independent.copy(),bl.copy(),final.copy(),ev[idx].copy(),t,
                                    f"{row['clip']} / {fi} / 净召回 {diffmask:+.2%}")
                                for k,h in select:best[k]=(h,entry)
                                if 'query' in c and idx==0:fixed.append(('固定样例',entry))
    out.mkdir(parents=True,exist_ok=True)
    pair=pair_statistics(samples)
    write(out/'pair_evidence.csv',pair)
    write(out/'pair_coverage.csv',coverage)
    write(out/'pixel_transitions.csv',pixels)
    write(out/'region_metrics.csv',regions)
    write(out/'evidence_by_confidence.csv',evidence)
    (out/'preview').mkdir(exist_ok=True)
    article(out/'preview',fixed+[(k,rec) for k,(_,rec) in best.items()])
    summarize(out,pixels,regions,evidence,pair,coverage,start)


def summarize(out,pixels,regions,evidence,pair,coverage,start):
    def groups(rows,keys):
        d=defaultdict(list)
        for r in rows:d[tuple(r[k] for k in keys)].append(r)
        return d
    def subset(rows,s):return [r for r in rows if r['scope']==s or s=='COMBINED']
    source=[];macro=[];region_table=[];associations=[];pair_table=[];bootstrap=[]
    for s in SCOPE:
        for comp in ('independent','within'):
            data=[r for r in subset(pixels,s) if r['comparison']==comp]
            sr=[]
            for (seed,n),rs in groups(data,('seed','source')).items():
                row=metrics({k:sum(r[k] for r in rs) for k in KEYS})
                clip_values=[]
                for clip in groups(rs,('clip',)).values():
                    v=metrics({k:sum(r[k] for r in clip) for k in KEYS})
                    v.update({k:mean([r[k] for r in clip]) for k in ('a_iou','b_iou','a_dice','b_dice')})
                    clip_values.append(v)
                row.update({k:mean([r[k] for r in clip_values]) for k in
                            ('delta_recall','delta_fpr','a_area','b_area','a_iou','b_iou','a_dice','b_dice')})
                sr.append(dict(scope=s,comparison=comp,seed=seed,source=n,**row))
            source.extend(sr)
            numeric=('delta_recall','delta_fpr','a_area','b_area','a_iou','b_iou','a_dice','b_dice')
            for seed in (17,29,'mean'):
                use=[r for r in sr if r['seed']==seed or seed=='mean']
                micro=metrics({k:sum(r[k] for r in use) for k in KEYS})
                macro.append(dict(scope=s,comparison=comp,seed=seed,**micro,
                    **{f'macro_{k}':mean([r[k] for r in use]) for k in numeric}))
            rng=np.random.default_rng(17029)
            for stat in ('delta_recall','delta_fpr'):
                v=np.array([mean([r[stat] for r in rr]) for rr in groups(sr,('source',)).values()])
                v=v[np.isfinite(v)]
                ci=np.percentile(v[rng.integers(0,len(v),(10000,len(v)))].mean(1),[2.5,97.5])
                bootstrap.append(dict(scope=s,comparison=comp,metric=stat,n=len(v),low=ci[0],high=ci[1]))
            rs=[r for r in subset(regions,s) if r['comparison']==comp]
            for (region,),rr in groups(rs,('region',)).items():
                count=sum(r['n'] for r in rr)
                agg={k:sum(r[k] for r in rr) for k in ('old_score','new_score','old_n','new_n','found','lost')}
                macro_rates=[]
                for ss in groups(rr,('seed','source')).values():
                    den=sum(r['n'] for r in ss)
                    if den:macro_rates.append([sum(r[k] for r in ss)/den for k in ('old_n','new_n','found','lost')])
                region_table.append(dict(scope=s,comparison=comp,region=region,pixels=count,
                    sources=len({r['source'] for r in rr if r['n']}),
                    old_mean_score=ratio(agg['old_score'],count),new_mean_score=ratio(agg['new_score'],count),
                    found_among_missed=ratio(agg['found'],count-agg['old_n']),
                    lost_among_detected=ratio(agg['lost'],agg['old_n']),
                    net_rate=ratio(agg['new_n']-agg['old_n'],count),
                    empty_frames=sum(r['n']==0 for r in rr),**agg,
                    **{f'macro_{k}':mean([r[i] for r in macro_rates]) for i,k in enumerate(('old_n','new_n','found','lost'))}))
        for (seed,branch,edge_scope,method),rs in groups(
                [r for r in pair if r['scope']==s],('seed','branch','edge_scope','method')).items():
            pair_table.append(dict(scope=s,seed=seed,branch=branch,edge_scope=edge_scope,method=method,
                sources=sum(np.isfinite(r['AUROC']) for r in rs),positive=sum(r['positive'] for r in rs),
                negative=sum(r['negative'] for r in rs),
                **{k:mean([r[k] for r in rs]) for k in ('AUROC','AP','brier')}))
        rr=subset(evidence,s)
        checks=[('recovered','still_missed'),('recovered','suppressed'),('new_false_positive','kept_background')]
        for lhs,rhs in checks:
            matches=[]
            for _,rs in groups(rr,('seed','source','bin')).items():
                by={k:[r for r in rs if r['outcome']==k] for k in (lhs,rhs)}
                n=[sum(x['n'] for x in by[k]) for k in (lhs,rhs)]
                if min(n)==0:continue
                match=dict(seed=rs[0]['seed'],source=rs[0]['source'],bin=rs[0]['bin'],weight=min(n))
                for k in ('space','time','support','time_dominant'):
                    for i,a in enumerate((lhs,rhs)):
                        match[f'{k}_{i}']=sum(r[k] for r in by[a])/n[i]
                matches.append(match)
            for (seed,n),ms in groups(matches,('seed','source')).items():
                den=sum(r['weight'] for r in ms)
                a={k:sum(r[k]*r['weight'] for r in ms)/den for k in ms[0] if k not in ('seed','source','bin','weight')}
                associations.append(dict(scope=s,seed=seed,source=n,lhs=lhs,rhs=rhs,bins=len(ms),weight=den,**a))
    pair_lookup={(r['scope'],r['seed'],r['branch'],r['edge_scope'],r['source'],r['method']):r for r in pair}
    pair_deltas=[]
    for key,r in pair_lookup.items():
        if key[-1]!='P4':continue
        a=pair_lookup[(*key[:-1],'P3')]
        pair_deltas.append(dict(**{k:r[k] for k in ('scope','seed','branch','edge_scope','source')},
                                **{k:r[k]-a[k] for k in ('AUROC','AP','brier')}))
    for fn,rs in [('source_deltas.csv',source),('transition_summary.csv',macro),('region_summary.csv',region_table),
                  ('association_summary.csv',associations),('pair_summary.csv',pair_table),
                  ('pair_source_deltas.csv',pair_deltas),('bootstrap.csv',bootstrap)]:
        write(out/fn,rs)
    confidence=[]
    for (scope,k),rows in groups(evidence,('scope','bin')).items():
        num=sum(r['n'] for r in rows if r['outcome']=='recovered')
        den=num+sum(r['n'] for r in rows if r['outcome']=='still_missed')
        confidence.append(dict(scope=scope,logit_low=BINS[k],logit_high=BINS[k+1],found=num,
                               missed_before=den,found_fraction=ratio(num,den)))
    write(out/'confidence_recovery.csv',confidence)
    meta=dict(seconds=time.monotonic()-start,packets=len(coverage),sampled_edge_rows=sum(sum(r[k] for k in
        ('uu_same','eu_same','uu_cross','eu_cross')) for r in coverage),
        trace_matches=sum(r['trace_overlaps'] for r in coverage),
        trace_max=max((r['trace_max_abs'] for r in coverage if np.isfinite(r['trace_max_abs'])),default=None))
    (out/'status.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.root,args.output)
