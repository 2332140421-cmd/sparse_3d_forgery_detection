"""Train only new V2 residual modules on the frozen DiffuEraser A protocol."""
import argparse
import hashlib
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F

from . import compatibility_run as v1
from .compatibility_v2_model import CompatibilityV2

pool,xy,core=v1.old,v1.xy,v1.core
old=pool.old
OUT=v1.OUT.parent/'pvst_diffueraser_forensic_compatibility_v2'
A=xy.OUT/'A_XY_VISUAL'
ARMS=('LOCAL_V2','COMPAT_C_V2')
SEEDS=(17,29)


def plan():
    p=core.read(xy.OUT/'protocol.json')
    cfg=core.read(xy.OUT/'config.json')
    assert core.digest(xy.OUT/'protocol.json')==cfg['protocol_sha256']
    assert all(core.digest(Path(f))==h for f,h in cfg['code'].items())
    assert core.read(A/'status.json')['updates']==735
    v=core.read(v1.OUT/'config.json')
    assert v['noiseprint']==v1.WEIGHT and v['dino_identity']==core.digest(xy.CORE/'identity.json')
    prior=core.read(v1.OUT/'protocol.json')
    assert all(prior['sets'][k]==p['sets'][k] for k in p['sets'])
    roles=[{r['source'] for r in rows} for rows in p['sets'].values()]+[set(p['protected_sources'])]
    assert sum(map(len,roles))==len(set.union(*roles))
    assert [sum(len(r['targets']) for r in rows) for rows in p['sets'].values()]==[1960,460,472]
    assert len(p['sets']['train'])==245 and len(roles[0])==237
    assert len(p['orders'])==3 and all(sorted(x)==list(range(245)) for x in p['orders'])
    paths=[Path(__file__),Path(__file__).with_name('compatibility_v2_model.py'),
           Path(__file__).with_name('compatibility_model.py'),Path(v1.__file__),
           Path(old.__file__),Path(xy.__file__)]
    manifest=dict(protocol=cfg['protocol_sha256'],base_sha256=core.digest(A/'epoch03.pt'),
        cache_identity=core.digest(v1.OUT/'config.json'),seeds=list(SEEDS),arms=list(ARMS),updates=735,
        supervised=5880,lr=cfg['lr'],weight_decay=cfg['weight_decay'],clip=cfg['clip'],
        weights=[.5,.5,.1,.1],code={str(x):core.digest(x) for x in paths})
    for name,data in [('config.json',manifest),('protocol.json',p)]:
        dest=OUT/name
        if dest.exists():assert core.read(dest)==data,dest
        else:core.save(dest,data)
    return p,manifest


def make(seed,compat):
    torch.manual_seed(seed)
    base=xy.XYDepth()
    cp=torch.load(A/'epoch03.pt',weights_only=True,map_location='cpu')
    assert cp['epoch']==3
    base.load_state_dict(cp['model'],strict=True)
    torch.manual_seed(seed)
    return CompatibilityV2(base,compat).cuda()


def fingerprint(base):
    return {k:hashlib.sha256(v.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()).hexdigest()
            for k,v in base.state_dict().items()}


def get_frame(p,row,j):
    i,rgb=row['frames'][j]
    return old.frame(p,row,i,rgb)


@torch.no_grad()
def prepare(model,p,row,fp32=False):
    t=time.monotonic()
    ids=torch.tensor([i for i,_ in row['frames']],device='cuda')
    selected=torch.tensor([j for j,(i,_) in enumerate(row['frames']) if str(i) in row['targets']],device='cuda')
    needed=torch.arange(len(ids),device='cuda') if model.relational else selected
    base=model.base
    features=[]; noise=[]; references=[]; details=[]
    selected_ids=set(selected.tolist())
    anchors=model.anchors
    positions=((anchors//31)*14+7)*432+(anchors%31)*14+7
    previous=torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        for j in needed.tolist():
            i,rgb=row['frames'][j]
            q=torch.load(v1.OUT/'features'/row['id']/f'{i:05}.pt',weights_only=True,map_location='cpu',mmap=True)
            assert q['rgb']==rgb and q['frame']==i and q['n'].shape==(1,240,432)
            n=q['n'].float()[None]
            support=F.avg_pool2d(F.pad(torch.ones_like(n),(0,2,0,12)),14)
            noise.append((F.avg_pool2d(F.pad(n,(0,2,0,12)),14)/support).reshape(558,1))
            path=OUT/'a_states_deterministic'/row['id']/f'{i:05}.pt'
            cache=torch.load(path,weights_only=True,map_location='cpu') if not fp32 and path.exists() else None
            if cache is not None:
                assert cache['frame']==i
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not fp32):
                if cache is None or j in selected_ids:
                    f=get_frame(p,row,j)
                    detail=old.detail(base,f)
                if cache is None:
                    c=f['centers'].cuda()
                    # The inherited A processes a single supervised frame per
                    # forward. Recompute its scatter reductions deterministically.
                    block=base.spatial(base.pool(f,torch.cat((c,c[:,:1]*0),1)),c,f['neighbors'].cuda())
                    u,raw,proj,grid,_=detail
                    ref=base.local.expand_detail(raw,grid[positions],u[positions],proj[positions]).float()
                    cache=dict(frame=i,blocks=block.cpu(),reference=ref.cpu())
                    if not fp32:core.atomic_torch(path,cache)
                features.append(cache['blocks'])
                if model.relational:references.append(cache['reference'])
                if j in selected_ids:details.append(detail)
    finally:
        torch.use_deterministic_algorithms(previous)
    refs=torch.stack(references).cuda() if model.relational else None
    values=torch.stack(features).cuda()
    if not model.relational:
        ids=ids[needed]
        selected=torch.arange(len(ids),device='cuda')
    torch.cuda.synchronize()
    return (values,torch.stack(noise).cuda(),ids,refs,selected),details,time.monotonic()-t


def forward(model,inputs,detail,local=True,relation=True,trace=False):
    states,local_states,info=model.features(*inputs,local=local,relation=relation,trace=trace)
    previous=torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        local_out=torch.stack([old.decode(model.base,model.base.pixel,f,s) for f,s in zip(detail,local_states,strict=True)])
        if model.relational and relation:
            final=torch.stack([old.decode(model.base,model.base.pixel,f,s) for f,s in zip(detail,states,strict=True)])
        else:
            final=local_out
    finally:
        torch.use_deterministic_algorithms(previous)
    return final,local_out,info


def targets(row):
    return [(i,mask) for i,mask in sorted(((int(i),m) for i,m in row['targets'].items()))]


def gt_for(row):
    return torch.from_numpy(np.stack([core.image(mask,'L')>=128 for _,mask in targets(row)])).cuda()


def norm_stats(info):
    base=info['base'].detach().norm().clamp_min(1e-12)
    return dict(base_norm=float(base),local_rel_l2=float(info['local_delta'].detach().norm()/base),
                relation_rel_l2=float(info['relation_delta'].detach().norm()/base) if 'relation_delta' in info else 0.)


def update(model,opt,loss,inputs,detail,gt,seed,probe=False):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    opt.zero_grad(set_to_none=True)
    with old.autocast():
        z,local,info=forward(model,inputs,detail)
        final_loss=loss(z,gt).sum()
        b=final_loss if not model.relational else loss(local,gt).sum()
        terms={'final':final_loss,'local':b}
        if model.relational:
            left,right,label,cross=v1.pair_indices(gt,inputs[-1],seed).T
            s,m=model.scores(info['descriptors'],left,right)
            terms.update(space=v1.paired_loss(s,label),time=v1.paired_loss(m,label))
            total=.5*(b+final_loss)+.1*(terms['space']+terms['time'])
        else:
            total=b
    torch.cuda.synchronize()
    end_fwd=time.monotonic()
    gr={}
    if probe:
        params=[model.forensic.weight,model.local_projection.weight]
        for k,v in terms.items():
            grads=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True)
            gr[k]=[float(g.float().norm()) if g is not None else 0. for g in grads]
    total.backward()
    torch.cuda.synchronize()
    end_bwd=time.monotonic()
    grads={name:float(v.grad.float().norm()) for name,v in model.named_parameters()
           if v.grad is not None and name in ('forensic.weight','local_projection.weight',
               'relation_projection.weight','rounds.0.space.product','temporal_qkv.weight')}
    assert torch.isfinite(total) and all(v.grad is None for v in model.base.parameters())
    torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.,error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    pair={}
    if model.relational:
        pair={str(k):int(((label==y)&(cross==c)).sum()) for k,(y,c) in enumerate(((0,0),(0,1),(1,0),(1,1)))}
    return dict(**{k:float(v.detach()) for k,v in terms.items()},**norm_stats(info),grad=grads,per_term_grad=gr,
                pairs=pair,forward=end_fwd-t,backward=end_bwd-end_fwd,optimizer=time.monotonic()-end_bwd,
                seconds=time.monotonic()-t,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


@torch.no_grad()
def packet(model,p,row,trace=False):
    inp,detail,_=prepare(model,p,row)
    with old.autocast():
        z,local,info=forward(model,inp,detail,trace=trace)
    result=dict(frame=np.array([i for i,_ in targets(row)]),gt=gt_for(row).cpu().numpy(),
                z=z.cpu().numpy(),local=local.cpu().numpy())
    if model.relational:
        left,right,label,cross=v1.pair_indices(torch.from_numpy(result['gt']).cuda(),inp[-1],17).T
        with old.autocast():
            s,t=model.scores(info['descriptors'],left,right)
        result.update(evidence=info['evidence'].cpu().numpy(),ref=info['references'].cpu().numpy(),
                      context_frames=inp[2].cpu().numpy(),pair_space=s.float().cpu().numpy(),
                      pair_time=t.float().cpu().numpy(),pair_label=label.cpu().numpy(),
                      pair_cross=cross.cpu().numpy())
        if trace:
            result.update(query=info['queries'].cpu().numpy(),trace=info['trace'].cpu().numpy(),
                          confidence=info['confidence'].cpu().numpy())
    return result


def optimizer(model,cfg):
    return torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],
                             lr=cfg['lr'],weight_decay=cfg['weight_decay'])


def compare_logits(z,baseline,threshold):
    err=(z-baseline).abs()
    return dict(max=float(err.max()),mean=float(err.mean()),
                flips=int(((z>=threshold)!=(baseline>=threshold)).sum()))


def smoke(p,cfg,loss):
    row=min(p['sets']['train'],key=lambda r:len(r['frames']))
    maximum=max(p['sets']['train'],key=lambda r:len(r['frames']))
    gt=gt_for(row)
    threshold=float(core.read(xy.OUT/'config.json').get('threshold',4.375))
    reference=make(17,False).eval()
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        b=[get_frame(p,row,j) for j,(i,_) in enumerate(row['frames']) if str(i) in row['targets']]
        original=torch.stack(reference.base(b,list(range(len(b)))))
        repeat=torch.stack(reference.base(b,list(range(len(b)))))
    torch.use_deterministic_algorithms(False)
    report=dict(video=row['id'],frames=len(row['frames']),repeat=compare_logits(repeat,original,threshold),
                counts={},runs={})
    del reference,b,repeat
    first=None
    for arm in ARMS:
        model=make(17,arm==ARMS[1]).eval()
        h=fingerprint(model.base)
        common={k:v.detach().cpu() for k,v in model.state_dict().items() if k.startswith(('forensic.','local_projection.'))}
        if first is None:first=common
        else: assert all(torch.equal(v,first[k]) for k,v in common.items())
        p32,details,_=prepare(model,p,row,fp32=True)
        with torch.no_grad():
            z,local,info=forward(model,p32,details)
            diff=compare_logits(z,original,threshold)
            assert diff['max']<=2e-5 and diff['flips']==0
            assert info['local_delta'].abs().max()==0
            if model.relational:assert info['relation_delta'].abs().max()==0
            stats=pool.metrics(dict(z=z.cpu().numpy(),gt=gt.cpu().numpy()),threshold)
            before=norm_stats(info)
        del z,local,info
        p16,detail,prep=prepare(model,p,row)
        with torch.no_grad(),old.autocast():
            torch.use_deterministic_algorithms(True)
            bf=torch.stack([model.base([get_frame(p,row,j)],[0])[0] for j,(i,_) in enumerate(row['frames'])
                            if str(i) in row['targets']])
            torch.use_deterministic_algorithms(False)
            out=forward(model,p16,detail)[0]
            cache_diff=compare_logits(out,bf,threshold)
            assert cache_diff['max']<=.02 and cache_diff['flips']==0,cache_diff
        print('PARITY',arm,diff,cache_diff,flush=True)
        del bf,out
        model.train()
        opt=optimizer(model,cfg)
        updates=[]
        for step in range(4):
            r=update(model,opt,loss,p16,detail,gt,17,probe=step==1)
            updates.append(r)
            print('SMOKE',arm,step+1,r,flush=True)
        assert all(np.isfinite(v) and v>0 for v in updates[1]['grad'].values())
        model.eval()
        with torch.no_grad():
            disable=compare_logits(forward(model,p32,details,local=False,relation=False)[0],original,threshold)
            assert disable['max']<=2e-5 and disable['flips']==0
            final,local,info=forward(model,p32,details)
            assert info['local_delta'].abs().max()>0
            response={}
            perturbed=list(p32)
            changed=p32[0].clone()
            if model.relational:
                j=int(p32[-1][0])
                other=next(v for v in range(len(changed)) if v not in set(p32[-1].tolist()))
                changed[other]*=-1
                perturbed[0]=changed
                after,l2,i2=forward(model,perturbed,details)
                assert torch.equal(local,l2)
                response=dict(temporal=float((info['evidence'][0,:,1]-i2['evidence'][0,:,1]).abs().max()),
                              logit=float((final[0]-after[0]).abs().max()),
                              relationship_off=float((final-local).abs().max()))
                assert min(response.values())>0 and info['relation_delta'].abs().max()>0
            else:
                changed[-1]*=-1
                perturbed[0]=changed
                after=forward(model,perturbed,details)[0]
                response=dict(other_frame_max=float((final[0]-after[0]).abs().max()))
                assert response['other_frame_max']==0
            after_stats=norm_stats(info)
        assert fingerprint(model.base)==h
        report['runs'][arm]=dict(fp32=diff,bf16_cache=cache_diff,initial_metrics=stats,before=before,
                                  after=after_stats,updates=updates,prep=prep,disabled=disable,response=response)
        report['counts'][arm]=dict(total=sum(v.numel() for v in model.parameters()),
            trainable=sum(v.numel() for v in model.parameters() if v.requires_grad),
            modules={k:sum(v.numel() for v in m.parameters()) for k,m in model.named_children()})
        del model,opt,p16,p32,detail,details,final,local,info,after,changed,perturbed
        if arm==ARMS[1]:del l2,i2
        torch.cuda.empty_cache()
    model=make(17,True).train()
    data,detail,prep=prepare(model,p,maximum)
    print('MAX_QUEUE',maximum['id'],len(data[2]),flush=True)
    r=update(model,optimizer(model,cfg),loss,data,detail,gt_for(maximum),17)
    report.update(device=torch.cuda.get_device_name(),maximum=r,maximum_clip=maximum['id'],
                  maximum_frames=len(data[2]),maximum_preparation=prep,
                  tokens=len(data[2])*558,edges=4*(len(data[2])**2*558*8-len(data[2])*8),
                  config=core.digest(OUT/'config.json'))
    core.save(OUT/'smoke.json',report)


def train(p,cfg,loss,resume):
    start=time.monotonic()
    for seed in SEEDS:
        for arm in ARMS:
            dest=OUT/str(seed)/arm
            assert resume or not dest.exists(),'Existing conditions require --resume'
            dest.mkdir(parents=True,exist_ok=True)
            if (dest/'complete.json').exists():continue
            model=make(seed,arm==ARMS[1])
            opt=optimizer(model,cfg)
            checkpoints=sorted(dest.glob('epoch[0-9][0-9].pt'))
            last=0; records=[]
            if checkpoints:
                cp=torch.load(checkpoints[-1],weights_only=True,map_location='cpu')
                model.load_state_dict(cp['model'],strict=True)
                opt.load_state_dict(cp['opt'])
                torch.set_rng_state(cp['rng'])
                torch.cuda.set_rng_state(cp['cuda'])
                last=cp['epoch'];records=cp['records']
            for epoch,order in enumerate(p['orders'],1):
                if epoch<=last:continue
                model.train()
                for i in order:
                    row=p['sets']['train'][i]
                    inp,detail,prep=prepare(model,p,row)
                    rec=update(model,opt,loss,inp,detail,gt_for(row),seed+len(records))
                    records.append(dict(epoch=epoch,video=row['id'],prepare=prep,supervised=len(row['targets']),**rec))
                    recent=np.mean([x['seconds']+x['prepare'] for x in records[-16:]])
                    print(seed,arm,f'epoch={epoch}/3 step={len(records)}/735 lr={cfg["lr"]} '
                          f'elapsed={time.monotonic()-start:.1f}s ETA_arm={(735-len(records))*recent:.1f}s',records[-1],flush=True)
                    del inp,detail
                model.eval()
                monitor=[]
                for split,row in [('train',p['sets']['train'][0]),('calibration',p['sets']['calibration'][0])]:
                    q=packet(model,p,row)
                    v1.write_packet(dest/f'{split}_monitor{epoch:02}.npz',q)
                    monitor.append(dict(split=split,video=row['id'],final=pool.metrics(q,0.),
                                        local=pool.metrics(dict(q,z=q['local']),0.)))
                core.atomic_torch(dest/f'epoch{epoch:02}.pt',dict(epoch=epoch,model=model.state_dict(),
                    opt=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),records=records))
                core.save(dest/'updates.json',records)
                print('MONITOR',seed,arm,epoch,monitor,flush=True)
                core.save(dest/f'monitor{epoch:02}.json',monitor)
            assert len(records)==735 and sum(x['supervised'] for x in records)==5880
            model.eval()
            for split in ('calibration','evaluation'):
                for j,row in enumerate(p['sets'][split]):
                    target=dest/f'{split}_{j:03}.npz'
                    if not target.exists():v1.write_packet(target,packet(model,p,row,split=='evaluation' and j==0))
                    print('EVAL',seed,arm,split,row['id'],flush=True)
            core.save(dest/'complete.json',dict(updates=735,supervised=5880))
            del model,opt
            torch.cuda.empty_cache()


def report(p):
    base=OUT/'BASE_A'
    base.mkdir(exist_ok=True)
    variants=[('base','BASE_A',base,'z')]
    for seed in SEEDS:
        variants.extend([(seed,ARMS[0],OUT/str(seed)/ARMS[0],'z'),
            (seed,ARMS[1]+'_local',OUT/str(seed)/ARMS[1],'local'),(seed,ARMS[1],OUT/str(seed)/ARMS[1],'z')])
    m=xy.metrics
    rows=[]; curves={}; summary=[]
    pair_rows=[]
    def packets(dest,key,split):
        for j,r in enumerate(p['sets'][split]):
            name=f'{split}_{j:03}.npz'
            if not (base/name).exists():shutil.copyfile(A/name,base/name)
            with np.load(dest/name) as q,np.load(base/name) as ref:
                assert q['frame'].tolist()==[i for i,_ in targets(r)]
                assert all(np.array_equal(q[x],ref[x]) for x in ('frame','gt'))
                yield r,dict(z=q[key],gt=q['gt'],extra={k:q[k] for k in ('pair_label','pair_space','pair_time','pair_cross') if k in q})
    for seed,arm,dest,key in variants:
        cut=m.calibrate(packets(dest,key,'calibration'))
        for r,q in packets(dest,key,'evaluation'):
            z,g=q['z'],q['gt']
            stats=pool.metrics(q,cut['threshold'])
            pred=z>=cut['threshold']
            stats.update(precision=float((pred&g).sum()/max(pred.sum(),1)),area=float(pred.mean()))
            _,tp,fp=m.score_groups(z,g)
            t,f=np.r_[0,np.cumsum(tp)],np.r_[0,np.cumsum(fp)]
            for pct in (.005,.01):
                j=np.searchsorted(f,pct*f[-1],side='right')-1
                j=np.searchsorted(t,t[j])
                stats.update({f'fpr_{pct}':f[j]/f[-1],f'recall_{pct}':t[j]/t[-1]})
            curves[seed,arm,r['source']]=m.ranking(z,g)
            rows.append(dict(seed=seed,arm=arm,source=r['source'],threshold=cut['threshold'],
                             calibration_FPR=cut['FPR'],**stats))
            e=q['extra']
            if arm==ARMS[1]:
                from sklearn.metrics import average_precision_score
                for scope in (0,1):
                    mask=e['pair_cross']==scope
                    y=e['pair_label'][mask]
                    for branch in ('space','time'):
                        z=e['pair_'+branch][mask]
                        pair_rows.append(dict(seed=seed,source=r['source'],scope=scope,branch=branch,n=len(y),
                            AP=float(average_precision_score(y,z)) if y.min(initial=1)==0 and y.max(initial=0)==1 else None,
                            positive=float(z[y==1].mean()) if (y==1).any() else None,
                            negative=float(z[y==0].mean()) if (y==0).any() else None))
    means={(s,a):np.mean([x for (ss,aa,_),x in curves.items() if (ss,aa)==(s,a)],axis=0) for s,a,_,_ in variants}
    cap=min(x[0,-1] for x in means.values())
    for seed,arm,_,_ in variants:
        i=max(0,int(np.searchsorted(means[seed,arm][0],cap+1e-12,side='right')-1))
        records=[r for r in rows if (r['seed'],r['arm'])==(seed,arm)]
        for r in records:r.update(zip(('matched_FPR','matched_recall'),curves[seed,arm,r['source']][:,i]))
        summary.append(dict(seed=seed,arm=arm,**{k:float(np.mean([v[k] for v in records])) for k in list(records[0])[3:]}))
    deltas=[]
    for seed in SEEDS:
        for a,b,bs in [(ARMS[0],'BASE_A','base'),(ARMS[1],ARMS[0],seed),
                       (ARMS[1],'BASE_A','base'),(ARMS[1],ARMS[1]+'_local',seed)]:
            for r in rows:
                if (r['seed'],r['arm'])!=(seed,a):continue
                ref=next(x for x in rows if (x['seed'],x['arm'],x['source'])==(bs,b,r['source']))
                deltas.append(dict(seed=seed,contrast=f'{a} − {b}',source=r['source'],
                    **{k:r[k]-ref[k] for k in list(r)[5:]}))
    for fn,rs in [('macro',summary),('sources',rows),('source_deltas',deltas),('pair_metrics',pair_rows)]:
        m.write_csv(OUT/f'{fn}.csv',rs)
    keys=('AP','IoU','Dice','recall','precision','FPR','area','matched_FPR','matched_recall')
    lines=['# PVST Forensic Compatibility V2 · 正式结果','',
           '本轮核心修正　严格继承并冻结成熟 A。','',
           '实际工作流　在 A 解码前分别加局部及关系特征残差。','',
           '权重继承　A epoch03 整体继承，训练新增模块。','',
           '已验证结果　同帧协议末轮结果如下，真片 FPR 未独立评价。','',
           '| 种子 | 条件 | AP | 固定 IoU | Dice | 召回 | 精确率 | 背景 FPR | 前景面积 | 匹配 FPR | 匹配召回 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['seed']} | {r['arm']} | {r['AP']:.5f} | "+' | '.join(f'{r[k]:.4%}' for k in keys[1:])+' |')
    lines+=['','阈值来自 460 帧，独立评价 472 帧。匹配 FPR 是逐视频扫阈值的排序诊断。',
            '逐来源与四项配对差值见 source_deltas.csv，同权重 local 与 final 用于读出诊断。',
            '编辑归属代理分类结果见 pair_metrics.csv。']
    text='\n'.join(lines)+'\n'
    (OUT/'result_card.md').write_text(text)
    print(text,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group()
    for flag in ('smoke','resume','report-only','plan-only'):flags.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    lock=core.exclusive_lock(OUT)
    torch.set_num_threads(4)
    p,cfg=plan()
    if args.plan_only:return
    if args.report_only:
        report(p)
        return
    assert torch.ones(1,device='cuda').sum().item()==1
    loss=xy.module('v2_pixel_loss',xy.HEAD/'head.py').pixel_terms
    if args.smoke:
        smoke(p,cfg,loss)
        return
    assert core.read(OUT/'smoke.json')['config']==core.digest(OUT/'config.json')
    train(p,cfg,loss,args.resume)
    report(p)
    core.save(OUT/'status.json',dict(status='COMPLETE',exit_code=0))


if __name__=='__main__':
    main()
