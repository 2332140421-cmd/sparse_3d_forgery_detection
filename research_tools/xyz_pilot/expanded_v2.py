"""Frozen V2 expansion across source groups, without evaluation-set calibration."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from . import compatibility_v2_run as v2
from .ainpaint_spatial import normalize_pad, token_grid
from .wide_block_prepare import DATA

v1,xy,core=v2.v1,v2.xy,v2.core
V2=v2.OUT
UNSEEN=V2.parent/'pvst_ainpaint_unseen_method_eval_v1'
OUT=V2.parent/'pvst_diffueraser_forensic_compatibility_v2_expanded_eval_v1'
MODELS=[('base','BASE_A')]+[(str(seed),arm) for seed in v2.SEEDS for arm in v2.ARMS]


def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))


def good(p,mode):
    try:
        with Image.open(p) as im:
            if im.size!=(432,240):return False
            im.convert(mode).load()
        return True
    except (OSError,ValueError):return False


def write(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def freeze():
    prior=core.read(V2/'protocol.json'); cfg=core.read(V2/'config.json')
    assert core.read(V2/'status.json')['status']=='COMPLETE'
    assert all(core.digest(Path(f))==h for f,h in cfg['code'].items())
    assert core.digest(v2.A/'epoch03.pt')==cfg['base_sha256']
    assert core.digest(v1.OUT/'config.json')==cfg['cache_identity']
    identity=core.read(xy.CORE/'identity.json')
    assert identity['revision']==core.read(DATA/'manifest.json')['revision']==core.read(UNSEEN/'summary.json')['revision']
    roles=core.read(DATA/'source_split_draft.json')['records']
    first=core.read(DATA/'first_run.json')
    t={r['source'] for r in first['train']}|{r['source'] for r in prior['sets']['train']}
    k={r['source'] for r in prior['sets']['calibration']}
    d={r['source'] for r in prior['sets']['evaluation']}
    protected={r['group'] for r in roles if r['prepared_split']=='test'}|set(prior['protected_sources'])
    common=defaultdict(dict)
    for r in read_csv(UNSEEN/'common_frames.csv'):
        common[r['clip']][int(r['frame'])]=r
    broken={(r['clip'],int(r['frame'])) for r in read_csv(UNSEEN/'exclusions.csv')
            if r['method']=='DiffuEraser' and r['reason']=='invalid_method_frame'}
    manifest=OUT/'manifest.json'
    old=core.read(manifest) if manifest.exists() else None
    population={r['group'] for r in roles if r['prepared_split']=='val' and common[r['clip']]}
    eligible=population-t-k-d-protected
    assert set.union(k,d)<=population
    saved={r['clip']:r for r in old['expanded']} if old else {}
    expanded=[]; partition=[]
    for r in roles:
        clip,source=r['clip'],r['group']
        include=source in eligible and r['prepared_split']=='val' and bool(common[clip])
        why=','.join(x for x,y in [('training',t),('calibration',k),('old_dev',d),('protected',protected)] if source in y)
        count=len(common[clip])
        if include:
            assert all(x['source']==source for x in common[clip].values())
            row=saved.get(clip)
            if row is None:
                folder=Path(next(iter(common[clip].values()))['DiffuEraser']).parent
                frames={int(p.stem):str(p) for p in sorted(folder.glob('*.png'))
                        if p.stem.isdecimal() and (clip,int(p.stem)) not in broken and good(p,'RGB')}
                targets={str(i):x['mask'] for i,x in sorted(common[clip].items())
                         if frames.get(i)==x['DiffuEraser'] and good(x['mask'],'L')}
                row=dict(id=f'DiffuEraser/{clip}',clip=clip,source=source,
                         frames=sorted([i,p] for i,p in frames.items()),targets=targets)
            count=len(row['targets'])
            if count:expanded.append(row)
            else:include=False;why='no_aligned_target'
        partition.append(dict(source_id=source,clip_id=clip,method='DiffuEraser',role=r['prepared_split'],
                 training=int(source in t),threshold=int(source in k),old_dev=int(source in d),
                 historical_eval=int(bool(common[clip])),protected=int(source in protected),
                 eligible=int(include),target_frames=count,reason='' if include else why or 'outside_verified_val'))
    weights={f'{s}/{a}':dict(path=str(weight(s,a)),sha256=core.digest(weight(s,a))) for s,a in MODELS} if expanded else {}
    inputs={str(x):core.digest(x) for x in (V2/'config.json',V2/'protocol.json',V2/'macro.csv',
            UNSEEN/'common_frames.csv',UNSEEN/'exclusions.csv',DATA/'source_split_draft.json',DATA/'first_run.json')}
    p=dict(expanded=expanded,old=prior['sets']['evaluation'],weights=weights,inputs=inputs,
           author_archive=core.read(UNSEEN/'summary.json')['archive_sha256'],valid_sources=len(population))
    if old is not None:assert old==p
    else:
        core.save(manifest,p)
        write('source_partition.csv',partition)
    print('FROZEN',len(eligible),len(expanded),sum(len(r['targets']) for r in expanded),
          'targets',sum(len(r['frames']) for r in expanded),'context',flush=True)
    return p,prior


def weight(seed,arm):
    return v2.A/'epoch03.pt' if seed=='base' else V2/seed/arm/'epoch03.pt'


class Features:
    def __init__(self):
        self.noise=None
        self.backbone=None
        self.reused=0
        self.new=0

    @torch.no_grad()
    def prepare(self,row):
        routes={}
        for i,rgb in row['frames']:
            key=f"{row['id']}/{i}"
            dest=OUT/'features'/row['id']/f'{i:05}.pt'
            routes[key]=str(dest)
            if dest.exists():continue
            existing=v1.OUT/'features'/row['id']/f'{i:05}.pt'
            if existing.exists():
                data=torch.load(existing,weights_only=True,map_location='cpu',mmap=True)
                assert data['rgb']==rgb and data['frame']==i
                a,n=data['a'],data['n']
                self.reused+=1
            else:
                im=torch.from_numpy(core.image(rgb,'RGB')).cuda()
                if self.noise is None:self.noise=v1.extractor('cuda')
                n=self.noise(im.permute(2,0,1)[None].float()/255)[0].cpu()
                original=xy.CORE/'cache'/row['id']/f'{i:05}.pt'
                if original.exists() and str(i) in row['targets']:
                    data=torch.load(original,weights_only=True,map_location='cpu',mmap=True)
                    assert data['frame_index']==i and tuple(data['work_hw'])==(240,432)
                    a=data['patch']
                else:
                    if self.backbone is None:
                        identity=core.read(xy.CORE/'identity.json')
                        ckpt=Path(core.read(xy.CORE/'R0.json')['checkpoint'])
                        assert core.digest(ckpt)==identity['checkpoint_sha256']
                        assert core.digest(core.WEIGHT)==identity['backbone_sha256']
                        net=core.build()
                        payload=torch.load(ckpt,weights_only=True,map_location='cpu')
                        assert payload['epoch']==3
                        core.load_adaptation(net,payload['adaptation_state'])
                        self.backbone=net.backbone.requires_grad_(False).eval().cuda()
                    image=normalize_pad(im)
                    with v2.old.autocast():
                        a=token_grid(self.backbone.forward_features(image),image.shape[-2:])[0].cpu()
                self.new+=1
            assert a.shape==(1024,18,31) and n.shape==(1,240,432)
            assert bool(torch.isfinite(a).all() and torch.isfinite(n).all())
            core.atomic_torch(dest,dict(a=a,n=n,patch=a,rgb=rgb,frame=i,frame_index=i,pts=i/30,
                                        work_hw=[240,432],dino_padded_hw=[252,434]))
        return {'cache_routes':routes}


def model_for(seed,arm):
    if seed=='base':
        base=xy.XYDepth()
        cp=torch.load(weight(seed,arm),weights_only=True,map_location='cpu')
        assert cp['epoch']==3
        base.load_state_dict(cp['model'],strict=True)
        return base.requires_grad_(False).eval().cuda()
    model=v2.make(int(seed),arm=='COMPAT_C_V2')
    cp=torch.load(weight(seed,arm),weights_only=True,map_location='cpu')
    assert cp['epoch']==3 and len(cp['records'])==735
    model.load_state_dict(cp['model'],strict=True)
    return model.requires_grad_(False).eval()


@torch.no_grad()
def predict(model,seed,row,p,expanded,trace=False):
    if seed=='base':
        with torch.inference_mode(),v2.old.autocast():
            z=[model([v2.get_frame(p,row,j)],[0])[0].cpu().numpy()
               for j,(i,_) in enumerate(row['frames']) if str(i) in row['targets']]
        return dict(z=np.stack(z),gt=v2.gt_for(row).cpu().numpy(),frame=np.array([i for i,_ in v2.targets(row)]))
    features=patch.object(v1,'OUT',OUT) if expanded else nullcontext()
    with features,patch.object(v2,'OUT',OUT):
        return v2.packet(model,p,row,trace=trace)


def replay(p,prior):
    row=min(p['old'],key=lambda r:len(r['frames']))
    j=p['old'].index(row)
    name=f'evaluation_{j:03}.npz'
    diagnostics=[]
    for seed,arm in MODELS:
        start=time.monotonic()
        with np.load(old_packet(seed,arm,name)) as ref:
            out=predict(model_for(seed,arm),seed,row,prior,False)
            assert all(np.array_equal(out[k],ref[k]) for k in ('frame','gt'))
            saved=thresholds()[seed,arm]
            for key in ('z','local') if arm=='COMPAT_C_V2' else ('z',):
                diff=np.abs(out[key]-ref[key])
                cutoff=thresholds()[seed,arm+'_local'] if key=='local' else saved
                flips=int(((out[key]>=cutoff)!=(ref[key]>=cutoff)).sum())
                # Historical BASE_A uses a nondeterministic GPU scatter;
                # tolerate roundoff while checking decisions and mean error.
                assert diff.max()<=.13 and diff.mean()<=.002 and flips<=max(3,int(.0001*diff.size)),(seed,arm,key,diff.max(),diff.mean(),flips)
                diagnostics.append(dict(seed=seed,arm=arm,key=key,max=float(diff.max()),mean=float(diff.mean()),
                                        flips=flips,seconds=time.monotonic()-start,video=row['id']))
    core.save(OUT/'replay.json',diagnostics)
    return diagnostics


def thresholds():
    return {(r['seed'],r['arm']):float(r['threshold']) for r in read_csv(V2/'macro.csv')}


def old_packet(seed,arm,name):
    return (V2/'BASE_A' if seed=='base' else V2/seed/arm)/name


def infer(p,rows):
    total=len(rows)*len(MODELS)
    done=0;start=time.monotonic(); timings=[]
    for row in rows:
        prepared=time.monotonic()
        loader=Features()
        inputs=loader.prepare(row)
        del loader
        torch.cuda.empty_cache()
        print('FEATURES',row['source'],row['clip'],len(row['frames']),time.monotonic()-prepared,flush=True)
        for seed,arm in MODELS:
            dest=OUT/'predictions'/seed/arm/f"{row['clip']}.npz"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                t=time.monotonic()
                model=model_for(seed,arm)
                data=predict(model,seed,row,inputs,True,trace=row==p['expanded'][0] and arm=='COMPAT_C_V2')
                v1.write_packet(dest,data)
                del model,data
                timings.append(dict(seed=seed,arm=arm,source=row['source'],clip=row['clip'],
                                    frames=len(row['frames']),seconds=time.monotonic()-t))
            done+=1
            elapsed=time.monotonic()-start
            print('EVAL',seed,arm,row['source'],row['clip'],f'{done}/{total}',
                  f'elapsed={elapsed:.1f}s ETA={elapsed/done*(total-done):.1f}s',flush=True)
    return timings


def average(xs):
    finite=[x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(finite)) if finite else np.nan


def score(z,g,cut):
    met=xy.module('exp_pixel_metrics',xy.metrics.LOW)
    pos=[(a,b) for a,b in zip(z,g) if b.any()]
    whole=met.score(z,g,cut)
    pred=z>=cut
    raw=dict(AP=average([met.ap(a,b) for a,b in pos]),
             IoU=average([met.score(a,b,cut)['IoU'] for a,b in pos]),
             Dice=average([met.score(a,b,cut)['Dice'] for a,b in pos]),
             FPR=whole['background_FPR'], recall=whole['recall'] if g.any() else np.nan,
             precision=float((pred&g).sum()/max(pred.sum(),1)),area=float(pred.mean()))
    if not g.any() or g.all():
        for cap in (.005,.01):
            raw.update({f'fpr_{cap}':np.nan,f'recall_{cap}':np.nan})
        return raw,np.full((2,len(xy.metrics.GRID)),np.nan)
    _,tp,fp=xy.metrics.score_groups(z,g)
    t,f=np.r_[0,np.cumsum(tp)],np.r_[0,np.cumsum(fp)]
    def at(budget):
        j=np.searchsorted(f,budget*f[-1],side='right')-1
        return np.searchsorted(t,t[j])
    for cap in (.005,.01):
        j=at(cap)
        raw.update({f'fpr_{cap}':float(f[j]/f[-1]),f'recall_{cap}':float(t[j]/t[-1])})
    j=at(xy.metrics.GRID)
    return raw,np.stack((f[j]/f[-1],t[j]/t[-1]))


def summarize(p):
    thresholds_=thresholds()
    clips=defaultdict(list)
    variants=list(MODELS)+[(str(seed),'COMPAT_C_V2_local') for seed in v2.SEEDS]
    for split, rows in [('OLD_DEV',p['old']),('EXPANDED_ONLY',p['expanded'])]:
        for j,row in enumerate(rows):
            for seed,arm in variants:
                local=arm.endswith('_local')
                path_arm=arm.removesuffix('_local')
                dest=old_packet(seed,path_arm,f'evaluation_{j:03}.npz') if split=='OLD_DEV' else OUT/'predictions'/seed/path_arm/f"{row['clip']}.npz"
                base=old_packet('base','BASE_A',f'evaluation_{j:03}.npz') if split=='OLD_DEV' else OUT/'predictions'/'base'/'BASE_A'/f"{row['clip']}.npz"
                with np.load(dest) as q,np.load(base) as ref:
                    assert np.array_equal(q['frame'],ref['frame']) and np.array_equal(q['gt'],ref['gt'])
                    assert q['frame'].tolist()==[i for i,_ in v2.targets(row)]
                    z,g=q['local' if local else 'z'],q['gt']
                    assert z.shape==g.shape==(len(row['targets']),240,432) and np.isfinite(z).all()
                    values,curve=score(z,g,thresholds_[seed,arm])
                clips[split,seed,arm,row['source']].append((values,curve,len(row['targets'])))
    source_rows=[]; macro=[]; deltas=[]; stats=[]
    labels={'OLD_DEV':p['old'],'EXPANDED_ONLY':p['expanded'],'COMBINED_DEV':p['old']+p['expanded']}
    rng=np.random.default_rng(17029)
    for scope,subset in labels.items():
        names=sorted({r['source'] for r in subset})
        sources={}
        for seed,arm in variants:
            for n in names:
                records=[r for (s,ss,a,name),vs in clips.items() if (ss,a,name)==(seed,arm,n)
                         and (s==scope or scope=='COMBINED_DEV') for r in vs]
                counts=sum(r[2] for r in records)
                assert counts==sum(len(r['targets']) for r in subset if r['source']==n)
                values={k:average([r[0][k] for r in records]) for k in records[0][0]}
                curves=[r[1] for r in records if np.isfinite(r[1]).all()]
                curve=np.mean(curves,axis=0) if curves else np.full_like(records[0][1],np.nan)
                sources[seed,arm,n]=(values,curve,len(records),counts)
        means={(seed,arm):np.nanmean([sources[seed,arm,n][1] for n in names],axis=0) for seed,arm in variants}
        cap=min(m[0,-1] for m in means.values())
        for seed,arm in variants:
            idx=int(np.searchsorted(means[seed,arm][0],cap+1e-12,side='right')-1)
            data=[]
            for n in names:
                values,curve,nclip,count=sources[seed,arm,n]
                values.update(matched_FPR=curve[0,idx],matched_recall=curve[1,idx])
                rec=dict(scope=scope,source=n,clips=nclip,frames=count,seed=seed,arm=arm,**values)
                source_rows.append(rec); data.append(rec)
            macro.append(dict(scope=scope,sources=len(names),frames=sum(r['frames'] for r in data),
                              seed=seed,arm=arm,**{k:average([r[k] for r in data]) for k in values}))
        for arm in v2.ARMS:
            paired=[r for r in macro if r['scope']==scope and r['arm']==arm]
            macro.append(dict(scope=scope,sources=len(names),frames=paired[0]['frames'],seed='mean',arm=arm,
                              **{k:average([r[k] for r in paired]) for k in values}))
        for a,b in [('COMPAT_C_V2','LOCAL_V2'),('COMPAT_C_V2','BASE_A'),('LOCAL_V2','BASE_A')]:
            for metric in ('AP','matched_recall','IoU','FPR'):
                both=[]
                for n in names:
                    vals=[sources[s,a,n][0][metric]-sources['base' if b=='BASE_A' else s,b,n][0][metric]
                          for s in ('17','29')]
                    y=average(vals)
                    deltas.append(dict(scope=scope,source=n,contrast=f'{a} − {b}',metric=metric,seed17=vals[0],seed29=vals[1],delta=y))
                    if np.isfinite(vals).all():both.append((n,y,*vals))
                if not both:continue
                x=np.array([r[1:] for r in both])
                v=x[:,0]; count=len(v)
                ci=np.percentile(v[rng.integers(0,count,(10000,count))].mean(1),[2.5,97.5]) if count>1 else (np.nan,np.nan)
                leave=(v.sum()-v)/(count-1) if count>1 else [np.nan]
                stats.append(dict(scope=scope,contrast=f'{a} − {b}',metric=metric,n=count,mean=v.mean(),median=np.median(v),
                    sd=v.std(ddof=1) if count>1 else np.nan,up=int((v>1e-9).sum()),flat=int((abs(v)<=1e-9).sum()),
                    down=int((v<-1e-9).sum()),seed17=x[:,1].mean(),seed29=x[:,2].mean(),
                    both_positive=int(((x[:,1:]>1e-9).all(1)).sum()),
                    best=both[v.argmax()][0],worst=both[v.argmin()][0],
                    leave_min=min(leave),leave_max=max(leave),ci_lo=ci[0],ci_hi=ci[1]))
    for name,items in [('macro.csv',macro),('sources.csv',source_rows),('source_deltas.csv',deltas),('paired_stats.csv',stats)]:
        write(name,items)
    report(macro,source_rows,deltas,stats,p)


def report(macro,source,deltas,stats,p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc')
    main='COMPAT_C_V2 − LOCAL_V2'
    new={r['source'] for r in p['expanded']}
    for metric,title in [('AP','逐来源 AP 增量'),('matched_recall','逐来源相近 FPR 召回增量')]:
        rows=sorted([r for r in deltas if (r['scope'],r['contrast'],r['metric'])==('COMBINED_DEV',main,metric)],
                    key=lambda r:r['delta'])
        fig,ax=plt.subplots(figsize=(8,6))
        ax.barh([r['source'] for r in rows],[r['delta']*(100 if metric!='AP' else 1) for r in rows],
                color=['#258478' if r['source'] in new else '#6d79a4' for r in rows])
        ax.axvline(0,color='#333',linewidth=.8)
        ax.set_title(title,fontproperties=font)
        ax.set_xlabel('绿色：新增来源；蓝色：原开发来源' + ('（百分点）' if metric!='AP' else ''),fontproperties=font)
        fig.tight_layout()
        fig.savefig(OUT/f'{metric}_deltas.png',dpi=140)
        plt.close(fig)
    log=['# PVST V2 扩展开发评价','',
         '**实际工作**　用既定末轮检查点评价额外 DiffuEraser 来源。','',
         f"完整历史合法验证共 {p['valid_sources']} 来源。新增 {len(new)} 来源、{len(p['expanded'])} 片段、"
         f"{sum(len(r['targets']) for r in p['expanded'])} 计分帧，{sum(len(r['frames']) for r in p['expanded'])} 上下文帧。"
         '与显式训练来源、原定阈、原开发及保护测试隔离。上游 AINPAINT Spatial 曾在整个验证池逐轮评价，'
         '公开原视频身份按历史保守归组确定，因此属于扩展开发评价。','',
         '所有阈值原样读取 V2 正式 macro.csv。匹配 FPR 各范围按原共同可达算法重新计算，'
         '保留原开发独立结果及每模型实际 FPR。AP、IoU、Dice 按正 GT 帧→片段→来源等权，'
         'FPR、召回、精确率及面积按片内像素→来源等权。无正 GT 记未定义。真片 FPR 未评价。','',
         '| 范围 | 来源 | 帧 | 种子 | 条件 | AP | IoU | Dice | 固定背景FPR | 匹配FPR | 匹配召回 |',
         '|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for r in macro:
        log.append(f"| {r['scope']} | {r['sources']} | {r['frames']} | {r['seed']} | {r['arm']} | {r['AP']:.5f} | "
                   +' | '.join(f'{r[k]:.4%}' for k in ('IoU','Dice','FPR','matched_FPR','matched_recall'))+' |')
    log+=['','| 范围 | AP 增量 | 召回增量 pp | IoU 增量 pp | AP 改善来源 | 召回改善来源 | AP 95% CI | 召回 95% CI pp |',
          '|---|---:|---:|---:|---:|---:|---|---|']
    for scope in ('OLD_DEV','EXPANDED_ONLY','COMBINED_DEV'):
        a,b,c,f=[next(x for x in stats if (x['scope'],x['contrast'],x['metric'])==(scope,main,k))
                 for k in ('AP','matched_recall','IoU','FPR')]
        log.append(f"| {scope} | {a['mean']:+.5f} | {100*b['mean']:+.2f} | {100*c['mean']:+.2f} | {a['up']}/{a['n']} | {b['up']}/{b['n']} | "
                   f"[{a['ci_lo']:+.5f}, {a['ci_hi']:+.5f}] | [{100*b['ci_lo']:+.2f}, {100*b['ci_hi']:+.2f}] |")
    log+=['','95% 区间为固定各范围匹配工作点后的条件性来源配对 bootstrap，10,000 次、种子 17029。'
          '种子成对留在来源内，不重新匹配 FPR。样本少，区间为探索性估计。逐项分布、正负方向和留一范围见 paired_stats.csv。','',
          '| 来源 | 分组 | 片段 | 帧 | BASE_A AP | LOCAL AP | C AP | ΔAP | Δ召回 pp | 17 ΔAP | 29 ΔAP |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n in sorted({r['source'] for r in p['old']+p['expanded']}):
        r=[x for x in source if x['scope']=='COMBINED_DEV' and x['source']==n]
        a,b,c=[average([x['AP'] for x in r if x['arm']==k]) for k in ('BASE_A','LOCAL_V2','COMPAT_C_V2')]
        ap,rec=[next(x for x in deltas if (x['scope'],x['source'],x['contrast'],x['metric'])==('COMBINED_DEV',n,main,k))
                for k in ('AP','matched_recall')]
        log.append(f"| {n} | {'新增' if n in new else '原开发'} | {r[0]['clips']} | {r[0]['frames']} | {a:.5f} | {b:.5f} | {c:.5f} | "
                   f"{ap['delta']:+.5f} | {100*rec['delta']:+.2f} | {ap['seed17']:+.5f} | {ap['seed29']:+.5f} |")
    a,b,f=[next(x for x in stats if (x['scope'],x['contrast'],x['metric'])==('EXPANDED_ONLY',main,k))
           for k in ('AP','matched_recall','FPR')]
    conclusion='两个种子均为正' if min(a['seed17'],a['seed29'],b['seed17'],b['seed29'])>0 else '两种子的 AP 与召回未全部为正'
    log+=['',f"新增范围 C−LOCAL 的 AP 为 {a['mean']:+.5f}，匹配召回为 {100*b['mean']:+.2f} pp，{conclusion}。"
          f"固定阈值背景 FPR 差 {100*f['mean']:+.3f} pp。AP 最大／最小增量来源分别为 {a['best']}／{a['worst']}，"
          f"留一范围 [{a['leave_min']:+.5f}, {a['leave_max']:+.5f}]。"
          f"召回最大／最小增量来源分别为 {b['best']}／{b['worst']}，"
          f"留一范围 [{100*b['leave_min']:+.2f}, {100*b['leave_max']:+.2f}] pp。",
          '结果只检验现有组合的跨来源定位稳定性，空间、时间与监督的独立贡献以及跨生成器泛化仍未验证。']
    (OUT/'report.md').write_text('\n'.join(log)+'\n')
    (OUT/'result_card.md').write_text('# V2 扩展开发结果卡\n\n'+log[-2]+'\n\n详见 report.md。\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group()
    for mode in ('plan-only','smoke','report-only'):
        modes.add_argument('--'+mode,action='store_true')
    args=ap.parse_args()
    lock=core.exclusive_lock(OUT)
    torch.set_num_threads(4)
    start=time.monotonic()
    p,prior=freeze()
    if not p['expanded'] or args.plan_only:return
    if not args.report_only:
        assert torch.ones(1,device='cuda').sum().item()==1
        if not (OUT/'replay.json').exists():replay(p,prior)
        if args.smoke:
            row=min(p['expanded'],key=lambda r:len(r['frames']))
            timing=infer(p,[row])
            core.save(OUT/'smoke.json',dict(seconds=time.monotonic()-start,row=row['id'],timing=timing,
                      device=torch.cuda.get_device_name()))
            return
        timing=infer(p,p['expanded'])
        core.save(OUT/'inference_cost.json',dict(seconds=time.monotonic()-start,clips=timing))
    summarize(p)
    core.save(OUT/'status.json',dict(status='COMPLETE',exit_code=0,seconds=time.monotonic()-start))

if __name__=='__main__':
    main()
