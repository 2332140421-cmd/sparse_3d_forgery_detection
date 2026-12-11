"""Terminal-only paired Relay-ViT adaptation on the frozen DiffuEraser inventory."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import time

import numpy as np
import torch

from . import relayformer_diffueraser as prep
from .fullvideo_matched import exclusive_lock
from .fullvideo_matched_data import atomic_torch

OUT=prep.DER/'pvst_diffueraser_relayformer_matched_v1'
SEEDS=(42,43)
ARMS=('RELAY_FRAME_ONLY','RELAY_VIDEO')
EPOCHS=20
BATCH=8
EVAL=(5,10,15,20)
BUDGETS=(.005,.01)
UPSTREAM='23c973fc956195537d85148d124d6a146243f6c9'


def freeze(path,value):
    packed=json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n'
    if path.exists():
        if path.read_text()!=packed:raise ValueError(f'Frozen artifact changed: {path}')
    else:
        tmp=path.with_suffix('.tmp');tmp.write_text(packed);tmp.replace(path)


def sample_plan(rows,seed,epochs=EPOCHS):
    rng=random.Random(seed)
    pools=[[] for _ in rows]
    seen=defaultdict(set);eligible=Counter()
    for r in rows:eligible[r['source']]+=len(r['relay_masks'])
    out=[]
    for ep in range(1,epochs+1):
        order=list(range(len(rows)));rng.shuffle(order)
        items=[];repeat=Counter();cycles=0
        for i in order:
            r=rows[i]
            if not pools[i]:
                pools[i]=sorted(r['starts']);rng.shuffle(pools[i])
                cycles+=int(ep>1)
            # A cycle is a permutation of legal starts; clips may overlap.
            start=pools[i].pop()
            ids=list(range(start,start+prep.CLIP))
            assert all(str(j) in r['relay_masks'] for j in ids)
            for j in ids:
                k=(r['id'],j)
                repeat[r['source']]+=int(k in seen[r['source']]);seen[r['source']].add(k)
            items.append(dict(video=i,video_id=r['id'],ids=ids,augmentation_seed=rng.getrandbits(32)))
        by={s:dict(unique=len(seen[s]),legal=n,coverage=len(seen[s])/n,
                    repeats_this_epoch=repeat[s],padding=0) for s,n in sorted(eligible.items())}
        n=sum(len(s) for s in seen.values())
        out.append(dict(epoch=ep,items=items,coverage=dict(clips=len(items),supervised=len(items)*prep.CLIP,
            unique=n,legal=sum(eligible.values()),coverage=n/sum(eligible.values()),repeat_frame_presentations=sum(repeat.values()),
            padding=0,restarted_start_cycles=cycles,by_source=by)))
    return out


def setup():
    protocol=prep.OUT/'protocol.json'
    p=prep.read(protocol)
    inv=prep.read(prep.OUT/'inventory.json')
    assert [len(p['sets'][s]) for s in ('train','calibration','evaluation')]==[245,8,8]
    assert [sum(len(r['targets']) for r in p['sets'][s]) for s in ('calibration','evaluation')]==[460,472]
    assert sum(len(r['relay_masks']) for r in p['sets']['train'])==19394
    sets=[{r['source'] for r in p['sets'][s]} for s in ('train','calibration','evaluation')]+[set(p['protected_sources'])]
    assert len(sets[0])==237 and sum(map(len,sets))==len(set.union(*sets))
    assert prep.digest(prep.WEIGHT)==prep.SHA
    for line in (prep.OUT/'upstream_files.sha256').read_text().splitlines():
        h,f=line.split(maxsplit=1)
        assert prep.digest(prep.UP/f)==h,f
    plans={s:sample_plan(p['sets']['train'],s) for s in SEEDS}
    for s,plan in plans.items():
        freeze(OUT/f'plan_{s}.json',plan)
    config=dict(upstream=UPSTREAM,weight=str(prep.WEIGHT),weight_sha256=prep.SHA,
        official_file_manifest=prep.digest(prep.OUT/'upstream_files.sha256'),
        protocol=str(protocol),protocol_sha256=prep.digest(protocol),original_protocol_sha256=inv['original_sha256'],
        code_sha256={Path(f).name:prep.digest(Path(f)) for f in (__file__,prep.__file__)},
        plan_sha256={str(s):prep.digest(OUT/f'plan_{s}.json') for s in SEEDS},seeds=SEEDS,arms=ARMS,
        epochs=EPOCHS,accumulation=BATCH,clip_len=5,canvas=512,updates_per_epoch=31,updates=620,supervision=24500,
        adamw=dict(betas=[.9,.999],weight_decay=.05,exclude_bias_and_1d=True),peak_lr=1e-5,min_lr=5e-7,
        warmup_updates=62,calibration_epochs=EVAL,fpr_budgets=BUDGETS,bf16=True,
        pretraining_exposure='unknown: no audited original-video crosswalk',resume='last_ended_epoch')
    freeze(OUT/'config.json',config)
    for rows in p['sets'].values():
        for r in rows:r['relay_masks']={int(k):v for k,v in r['relay_masks'].items()}
    return p,plans


def lr_multiplier(index):
    if index<62:return (index+1)/62
    return .05+.95*(1+math.cos(math.pi*(index-62)/(619-62)))/2


def updates(items):
    for start in range(0,len(items),BATCH):yield items[start:start+BATCH]


def opt_params(model):
    decay=[]; no_decay=[]
    for name,p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim<=1 or name.endswith('.bias') else decay).append(p)
    return [dict(params=decay,weight_decay=.05),dict(params=no_decay,weight_decay=0.)]


def rng_state():
    kind,arr,n,flag,last=np.random.get_state()
    return dict(python=random.getstate(),numpy=(kind,arr.tolist(),n,flag,last),
                torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    kind,arr,n,flag,last=state['numpy']
    np.random.set_state((kind,np.array(arr,dtype=np.uint32),n,flag,last))
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def train_epoch(model,opt,schedule,p,ep,dataset,aug,edges,seed,arm):
    model.train()
    stats=[]; wall=time.monotonic()
    batches=list(updates(ep['items']))
    assert [len(x) for x in batches]==[8]*30+[5]
    for idx,group in enumerate(batches,1):
        opt.zero_grad(set_to_none=True)
        lr=opt.param_groups[0]['lr'];tic=time.monotonic(); io=0.; vals=[]
        for it in group:
            row=p['sets']['train'][it['video']]
            random.seed(it['augmentation_seed']);np.random.seed(it['augmentation_seed'])
            stamp=time.monotonic()
            x,y,_=prep.batch(row,it['ids'],dataset,aug,True)
            io+=time.monotonic()-stamp
            x,y=x.cuda(),y.cuda()
            mask=edges(y)[:,None]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result=prep.run(model,x,y,mask)
                loss=result['backward_loss']
            assert torch.isfinite(loss)
            (loss/len(group)).backward()
            vals.append(float(loss.detach()))
        opt.step();schedule.step();torch.cuda.synchronize()
        record=dict(update=(ep['epoch']-1)*31+idx,clips=len(group),supervised=5*len(group),
                    loss=mean(vals),lr=lr,seconds=time.monotonic()-tic,io_seconds=io)
        stats.append(record)
        print(seed,arm,f"epoch {ep['epoch']}/20 update {record['update']}/620",record,flush=True)
    print(seed,arm,'epoch coverage',{k:v for k,v in ep['coverage'].items() if k!='by_source'},flush=True)
    return dict(epoch=ep['epoch'],updates=stats,loss=mean(q['loss'] for q in stats for _ in range(q['clips'])),
                seconds=time.monotonic()-wall,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


def eval_packets(model,p,split,dest,transform,aug):
    dest.mkdir(parents=True,exist_ok=True)
    model.eval()
    for j,row in enumerate(p['sets'][split]):
        name=dest/f'{j:03}.npz'
        if name.exists():
            packet(name,row)
            continue
        out,_=prep.full_eval(model,row,transform,aug)
        keys=sorted(out)
        assert keys==sorted(map(int,row['targets']))
        tmp=name.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,frame=keys,z=np.stack([out[i][0] for i in keys]),gt=np.stack([out[i][1] for i in keys]))
        tmp.replace(name)
        print('EVAL',dest,split,row['source'],len(keys),flush=True)


def packet(path,row):
    with np.load(path,allow_pickle=False) as f:q={k:f[k] for k in ('frame','z','gt')}
    assert q['frame'].tolist()==sorted(map(int,row['targets']))
    assert q['z'].dtype==np.float32 and q['gt'].dtype==bool and q['z'].shape==q['gt'].shape==(len(q['frame']),240,432)
    assert np.isfinite(q['z']).all()
    return q


def calibration_threshold(packets,budget):
    n=sum(int((~q['gt']).sum()) for q in packets)
    allowed=int(n*budget)
    tails=[];positives=[]
    for q in packets:
        z,g=q['z'],q['gt']
        bg=z[~g]
        k=max(0,len(bg)-allowed-1)
        tails.append(np.partition(bg,k)[k:])
        positives.append(z[g])
    highest=np.concatenate(tails)
    cutoff=np.partition(highest,len(highest)-allowed-1)[-allowed-1]
    pos=np.concatenate(positives); usable=pos[pos>cutoff]
    if len(usable):threshold=usable.min()
    else:threshold=np.nextafter(max(q['z'].max() for q in packets),np.float32(np.inf))
    return dict(threshold=float(threshold),FPR=sum(int((x>=threshold).sum()) for x in tails)/n,
                recall=float((pos>=threshold).mean()))


def ranking(q,grid):
    z,g=q['z'].ravel(),q['gt'].ravel()
    _,ix=np.unique(z,return_inverse=True)
    ix=ix.ravel()
    pos=np.bincount(ix[g],minlength=int(ix.max())+1)
    neg=np.bincount(ix)-pos
    fp=np.r_[0,neg[::-1].cumsum()];tp=np.r_[0,pos[::-1].cumsum()]
    allowed=np.searchsorted(fp,grid*fp[-1],side='right')-1
    first=np.searchsorted(tp,tp[allowed])
    return np.stack([fp[first]/fp[-1],tp[first]/tp[-1]])


def ap(q):
    from sklearn.metrics import average_precision_score
    return mean(average_precision_score(y.ravel(),x.ravel()) for x,y in zip(q['z'],q['gt']) if y.any())


def operating(q,t):
    y=q['gt'];x=q['z']>=t
    tp=(x&y).sum((1,2)); fp=(x&~y).sum((1,2)); n=y.sum((1,2)); good=n>0
    return dict(IoU=float(np.mean((tp/(n+fp).clip(1))[good])),Dice=float(np.mean((2*tp/(n+tp+fp).clip(1))[good])),
        recall=float(tp.sum()/n.sum()),FPR=float(fp.sum()/(~y).sum()))


def macro(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]}


def calibrated(p,dest,epoch):
    folder=dest/f'calibration_{epoch:02}'
    path=folder/'metrics.json'
    if path.exists():return prep.read(path)
    by={r['source']:packet(folder/f'{j:03}.npz',r) for j,r in enumerate(p['sets']['calibration'])}
    thresholds={str(b):calibration_threshold(list(by.values()),b) for b in BUDGETS}
    rows=[]
    for name,q in by.items():
        values=dict(source=name,AP=ap(q))
        for label,t in [('zero',0.),*((b,c['threshold']) for b,c in thresholds.items())]:
            values.update({f'{k}_{label}':v for k,v in operating(q,t).items()})
        rows.append(values)
    result=dict(epoch=epoch,thresholds=thresholds,sources=rows,macro=macro([{k:v for k,v in r.items() if k!='source'} for r in rows]))
    freeze(path,result)
    return result


def selected_epoch(scores):
    return max(scores,key=lambda q:(q['macro']['AP'],-q['epoch']))['epoch']


def run_arm(p,plan,seed,arm,resume,phase):
    dest=OUT/str(seed)/arm
    if (dest/'training.json').is_file():return
    if dest.exists() and not resume:raise RuntimeError('Existing partial run: use --resume')
    dest.mkdir(parents=True,exist_ok=True)
    phase[0]='training'
    prep.seed(seed)
    mod,aug=prep.official()
    model=prep.model_init(mod).cuda()
    model.frame_only=arm==ARMS[0]
    optim=torch.optim.AdamW(opt_params(model),lr=1e-5,betas=(.9,.999))
    schedule=torch.optim.lr_scheduler.LambdaLR(optim,lr_multiplier)
    aug_train=prep.make_transform(aug,True);aug_eval=prep.make_transform(aug,False)
    edges=aug.EdgeMaskGenerator(7).cuda()
    params=dict(total=sum(v.numel() for v in model.parameters()),
                trainable=sum(v.numel() for v in model.parameters() if v.requires_grad))
    params['frozen']=params['total']-params['trainable']
    ckpts=sorted(dest.glob('epoch_*.pt'))
    def load_weight(epoch):
        cp=torch.load(dest/f'epoch_{epoch:02}.pt',map_location='cpu',weights_only=True,mmap=True)
        model.load_state_dict(cp['model'])
        return cp
    history=[]; done=0
    if ckpts:
        done=int(ckpts[-1].stem.rsplit('_',1)[1]); cp=load_weight(done)
        assert (cp['seed'],cp['arm'],cp['epoch'],cp['next_sample'])==(seed,arm,done,done*245)
        assert cp['config_sha256']==prep.digest(OUT/'config.json')
        optim.load_state_dict(cp['optimizer']);schedule.load_state_dict(cp['scheduler'])
        assert schedule.last_epoch==done*31
        restore_rng(cp['rng']);history=cp['history'];del cp
    start=time.monotonic()
    for ep in plan:
        epoch=ep['epoch']
        if epoch>done:
            phase[0]='training'
            torch.cuda.reset_peak_memory_stats()
            stats=train_epoch(model,optim,schedule,p,ep,aug_train,aug,edges,seed,arm)
            history.append(stats)
            atomic_torch(dest/f'epoch_{epoch:02}.pt',dict(model=model.state_dict(),optimizer=optim.state_dict(),
                scheduler=schedule.state_dict(),rng=rng_state(),history=history,seed=seed,arm=arm,epoch=epoch,
                next_sample=epoch*245,config_sha256=prep.digest(OUT/'config.json')))
        if epoch in EVAL and epoch>=done:
            phase[0]='calibration'
            folder=dest/f'calibration_{epoch:02}'
            eval_packets(model,p,'calibration',folder,aug_eval,aug)
            metric=calibrated(p,dest,epoch)
            print(seed,arm,'CALIBRATION',epoch,metric['macro'],metric['thresholds'],flush=True)
    assert len(history)==20 and sum(len(r['updates']) for r in history)==620
    assert sum(q['supervised'] for r in history for q in r['updates'])==24500
    phase[0]='calibration'
    chosen=selected_epoch([calibrated(p,dest,e) for e in EVAL])
    freeze(dest/'training.json',dict(history=history,parameters=params,selected=chosen,updates=620,supervised=24500,
            train_epoch_seconds=sum(r['seconds'] for r in history),
            training_invocation_wall_seconds=time.monotonic()-start,
            peak_allocated=max(r['allocated'] for r in history),peak_reserved=max(r['reserved'] for r in history)))
    del model,optim,schedule
    torch.cuda.empty_cache()


def evaluate_arm(p,seed,arm):
    dest=OUT/str(seed)/arm
    if (dest/'complete.json').is_file():return
    t=time.monotonic()
    selected=prep.read(dest/'training.json')['selected']
    mod,aug=prep.official()
    model=prep.model_init(mod).cuda()
    model.frame_only=arm==ARMS[0]
    transform=prep.make_transform(aug,False)
    for epoch in sorted({20,selected}):
        f=dest/f'epoch_{epoch:02}.pt'
        cp=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
        assert (cp['seed'],cp['arm'],cp['epoch'])==(seed,arm,epoch)
        assert cp['config_sha256']==prep.digest(OUT/'config.json')
        model.load_state_dict(cp['model']);del cp
        eval_packets(model,p,'evaluation',dest/f'evaluation_{epoch:02}',transform,aug)
    freeze(dest/'complete.json',dict(status='COMPLETE',selected=selected,updates=620,supervised=24500,
                                     evaluation_invocation_seconds=time.monotonic()-t))
    del model
    torch.cuda.empty_cache()


def csv_file(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    tmp.replace(path)


def summarize(p):
    assert all((OUT/str(s)/a/'complete.json').is_file() for s in SEEDS for a in ARMS), 'Missing completed conditions'
    grid=np.arange(1001)/100000
    rows=[];sources=[];differences=[];source_diff=[]
    for kind in ('epoch20','selected'):
        for seed in SEEDS:
            by={};curves={}
            for arm in ARMS:
                dest=OUT/str(seed)/arm
                epoch=20 if kind=='epoch20' else prep.read(dest/'complete.json')['selected']
                cal=calibrated(p,dest,epoch)
                for j,r in enumerate(p['sets']['evaluation']):
                    q=packet(dest/f'evaluation_{epoch:02}'/f'{j:03}.npz',r)
                    # Verify the saved evaluation GT against the frozen source masks.
                    from PIL import Image
                    gt=[]
                    for i in q['frame']:
                        with Image.open(r['relay_masks'][int(i)]) as im:gt.append(np.array(im.convert('L'))>127)
                    assert np.array_equal(q['gt'],np.stack(gt))
                    name=r['source']
                    vals=dict(AP=ap(q))
                    for label,t in [('zero',0.),*((b,c['threshold']) for b,c in cal['thresholds'].items())]:
                        vals.update({f'{k}_{label}':v for k,v in operating(q,t).items()})
                    curves[arm,name]=ranking(q,grid)
                    by[arm,name]=vals
                rows.append(dict(selection=kind,seed=seed,arm=arm,epoch=epoch,
                    **{f'threshold_{b}':cal['thresholds'][str(b)]['threshold'] for b in BUDGETS}))
            names=[r['source'] for r in p['sets']['evaluation']]
            macro_curve={a:np.mean([curves[a,n] for n in names],axis=0) for a in ARMS}
            target=min(c[0,500] for c in macro_curve.values())
            for arm in ARMS:
                k=int(np.searchsorted(macro_curve[arm][0,:501],target+1e-12,side='right')-1)
                for n in names:
                    fpr,rr=curves[arm,n]
                    by[arm,n].update(matched_FPR=fpr[k],matched_recall=rr[k],
                                     cap005_FPR=fpr[500],cap005_recall=rr[500],
                                     cap010_FPR=fpr[1000],cap010_recall=rr[1000])
                    sources.append(dict(selection=kind,seed=seed,arm=arm,source=n,**by[arm,n]))
                next(r for r in rows if (r['selection'],r['seed'],r['arm'])==(kind,seed,arm)).update(macro([by[arm,n] for n in names]))
            a,b=rows[-2:]; keys=list(by[ARMS[0],names[0]])
            differences.append(dict(selection=kind,seed=seed,**{k:b[k]-a[k] for k in keys}))
            for n in names:
                a,b=[by[arm,n] for arm in ARMS]
                source_diff.append(dict(selection=kind,seed=seed,source=n,**{k:b[k]-a[k] for k in keys}))
        for arm in ARMS:
            rr=[r for r in rows if r['selection']==kind and r['arm']==arm]
            rows.append(dict(selection=kind,seed='mean',arm=arm,epoch='',
                **{f'threshold_{b}':'' for b in BUDGETS},**{k:mean(r[k] for r in rr) for k in keys}))
        rr=[r for r in differences if r['selection']==kind]
        differences.append(dict(selection=kind,seed='mean',**{k:mean(r[k] for r in rr) for k in keys}))
        for n in names:
            rr=[r for r in source_diff if r['selection']==kind and r['source']==n]
            source_diff.append(dict(selection=kind,seed='mean',source=n,**{k:mean(r[k] for r in rr) for k in keys}))
    for f,rr in [('macro',rows),('sources',sources),('paired_deltas',differences),('source_deltas',source_diff)]:
        csv_file(OUT/f'{f}.csv',rr)
    lines=['# Relay-ViT DiffuEraser 迁移适配','',
        '**本轮核心工作**　同一视频发布权重下，只比较允许或屏蔽异帧中继。','',
        '**实际数据流**　5 帧 RGB → 512 画布 → 官方局部／全局中继 → 逐帧头 → 240×432 像素。','',
        '**实际执行情况与结果**　两种子、四条件均 20 轮／620 更新／24,500 帧呈现。预训练的原视频暴露未核实。真片 FPR 未评价。','',
        '460 帧既用于开发选择又用于阈值确定；472 帧仅在训练后评分。第 20 轮为主，选中轮为附表。AP、前景 IoU、Dice 先按正 GT 帧再按来源平均；召回、背景 FPR 先汇视频像素再按来源等权。匹配召回来自独立集逐视频扫阈，仅作排序诊断。']
    for kind,title in [('epoch20','第 20 轮主表'),('selected','确定集选择附表')]:
        lines+=['','## '+title,'','|种子|条件|轮|AP|零阈值 IoU／Dice／召回／FPR|0.5% 迁移 IoU／召回／FPR|1.0% 迁移 IoU／召回／FPR|匹配 FPR／召回|','|---|---|---:|---:|---|---|---|---|']
        for r in rows:
            if r['selection']!=kind:continue
            groups=[('IoU_zero','Dice_zero','recall_zero','FPR_zero'),('IoU_0.005','recall_0.005','FPR_0.005'),('IoU_0.01','recall_0.01','FPR_0.01'),('matched_FPR','matched_recall')]
            lines.append(f"|{r['seed']}|{r['arm']}|{r['epoch']}|{r['AP']:.5f}|"+'|'.join('／'.join(f'{r[k]:.4%}' for k in ks) for ks in groups)+'|')
        lines+=['','B−A：']
        for d in differences:
            if d['selection']==kind:lines.append(f"- {d['seed']}：AP {d['AP']:+.5f}；匹配召回 {100*d['matched_recall']:+.3f} pp；0.5% 迁移 IoU {100*d['IoU_0.005']:+.3f} pp。")
    lines+=['','完整来源差值见 source_deltas.csv。资源及逐轮损失见各条件 training.json；有用帧覆盖见 plan_42.json、plan_43.json。与其他骨干的历史结果不作时序归因。']
    t=OUT/'result_card.tmp';t.write_text('\n'.join(lines)+'\n');t.replace(OUT/'result_card.md')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    options=parser.add_mutually_exclusive_group()
    for a in ('plan-only','resume','score-only'):options.add_argument('--'+a,action='store_true')
    args=parser.parse_args()
    lock=exclusive_lock(OUT)
    started=time.monotonic()
    torch.set_num_threads(4)
    p,plans=setup()
    if args.plan_only:
        for seed,plan in plans.items():
            print(seed,{k:v for k,v in plan[-1]['coverage'].items() if k!='by_source'},flush=True)
        return
    phase=['setup']; condition=None
    try:
        if not args.score_only:
            if not args.resume and any((OUT/str(s)/a).exists() and not (OUT/str(s)/a/'training.json').exists()
                                       for s in SEEDS for a in ARMS):
                raise RuntimeError('Partial run exists; use --resume')
            assert torch.cuda.is_available(),'CUDA unavailable'
            print('CUDA',torch.cuda.get_device_name(),flush=True)
            for seed in SEEDS:
                for arm in ARMS:
                    condition=[seed,arm];run_arm(p,plans[seed],seed,arm,args.resume,phase)
            phase[0]='evaluation'
            for seed in SEEDS:
                for arm in ARMS:
                    condition=[seed,arm];evaluate_arm(p,seed,arm)
        phase[0]='summary';condition=None
        summarize(p)
        freeze(OUT/'complete.json',dict(status='COMPLETE',exit_code=0))
        print('Invocation elapsed seconds',time.monotonic()-started,flush=True)
    except Exception as exc:
        prep.save(OUT/f'failure_{phase[0]}_{time.time_ns()}.json',dict(phase=phase[0],condition=condition,error=repr(exc)))
        raise


if __name__=='__main__':main()
