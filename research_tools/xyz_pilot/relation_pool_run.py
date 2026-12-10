"""Paired pool-order experiment: shared frozen pre-temporal features to pixel logits."""
import argparse
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import time
import numpy as np
import torch

from . import group_interaction_run as old
from .relation_pool_model import ARMS,PoolOrder

core,xy=old.core,old.xy
OUT=old.OUT.parent/'pvst_diffueraser_relation_pool_order_v1'
SEEDS=(17,29)
PRE=old.OUT
PA=PRE/'FULL_ADD'/'epoch03.pt'


def plan():
    p=core.read(PRE/'protocol.json'); c=core.read(PRE/'config.json')
    assert core.read(PRE/'status.json')['status']=='COMPLETE'
    assert core.digest(PRE/'protocol.json')==c['protocol']
    assert core.digest(old.CKPT)==c['checkpoint_sha256']
    assert all(core.digest(Path(f))==h for f,h in c['code'].items())
    roles={s:{r['source'] for r in rows} for s,rows in p['sets'].items()}
    roles['protected']=set(p['protected_sources'])
    assert all(roles[a].isdisjoint(roles[b]) for a,b in combinations(roles,2))
    assert len(p['sets']['train'])==245 and len(p['orders'])==3
    assert all(sorted(o)==list(range(245)) for o in p['orders'])
    assert all(len(r['targets'])==8 for r in p['sets']['train'])
    monitor=[min((r for r in p['sets']['train'] if r['source']==s),key=lambda r:r['id'])
             for s in sorted(roles['train'])[:8]]
    audit={}
    for split,rows in p['sets'].items():
        total=0
        for row in rows:
            ids=[i for i,_ in row['frames']]
            assert ids==sorted(set(ids)) and set(map(int,row['targets']))<=set(ids)
            for i,rgb in row['frames']:
                assert all(f.is_file() and f.stat().st_size for f in (Path(rgb),old.route(p,row,i)))
            assert all(Path(f).is_file() for f in row['targets'].values())
            assert (PRE/'blocks'/row['id']/'states.pt').is_file()
            total+=len(row['targets'])
        audit[split]=dict(sources=len(roles[split]),videos=len(rows),frames=total,
                          max_context=max(len(r['frames']) for r in rows))
    assert [audit[k]['frames'] for k in ('train','calibration','evaluation')]==[1960,460,472]
    cfg=dict(protocol=c['protocol'],parent_config=core.digest(PRE/'config.json'),full_add=core.digest(PA),
             frozen_a=c['checkpoint_sha256'],seeds=SEEDS,arms=ARMS,groups=16,state=1024,heads=8,
             layers=4,attention_width=256,ff_width=1024,lr=c['lr'],weight_decay=c['weight_decay'],
             clip=c['clip'],precision=c['precision'],loss=c['loss'],audit=audit,updates=735,exposures=5880,
             monitor=[dict(id=r['id'],source=r['source'],frames=sorted(map(int,r['targets']))) for r in monitor],
             code={str(f):core.digest(f) for f in (Path(__file__),Path(__file__).with_name('relation_pool_model.py'))})
    for name,item in [('config.json',cfg),('protocol.json',p)]:
        file=OUT/name
        if file.exists():assert core.read(file)==json.loads(json.dumps(item)),file
        else:core.save(file,item)
    print('frozen plan',audit,flush=True)
    return p,cfg,monitor


def build():
    a,group,pixel=old.build()
    cp=torch.load(PA,weights_only=True,map_location='cpu')
    assert cp['epoch']==3
    group.load_state_dict(cp['net'],strict=True)
    pixel.load_state_dict(cp['pixel'],strict=True)
    return a,group.requires_grad_(False).eval().cuda(),pixel.cuda()


@torch.no_grad()
def observation(group,p,row,save=True):
    ids=torch.tensor([i for i,_ in row['frames']],device='cuda')
    blocks,n,hit=old.block_cache(None,p,row,PRE/'blocks'/row['id']/'states.pt')
    assert n==0 and hit
    blocks=blocks.cuda()
    dest=OUT/'groups'/row['id']/'pretemporal.pt'
    if save and dest.exists():
        item=torch.load(dest,weights_only=True,map_location='cpu')
        assert item['ids']==ids.tolist()
        return blocks,tuple(item['inputs'][k].cuda() for k in range(4)),ids
    # Reuse frozen FULL_ADD assignments, before its first temporal layer.
    with old.autocast():
        q=group.queries+group.context(blocks.mean((0,1))).unsqueeze(0)
        s=(group.keys(blocks)@q.T).float()/512**.5
        w=s.softmax(1)
        member=s.softmax(-1)
        g=torch.bmm(w.transpose(1,2).to(blocks.dtype),blocks)
    occup=[]; coords=[]
    index=xy.ROUTE['index']
    for i,_ in row['frames']:
        f=torch.load(old.route(p,row,i),weights_only=True,map_location='cpu',mmap=True)
        assert f['frame_index']==i and tuple(f['work_hw'])==xy.HW
        xyz=f['xyz_provider'].float().reshape(-1,3)/xy.SCALE
        valid=f['valid'].flatten().bool()&torch.isfinite(xyz).all(-1)
        count=torch.zeros(558).index_add_(0,index[valid],torch.ones(int(valid.sum())))
        total=torch.zeros(558,3).index_add_(0,index[valid],xyz[valid])
        occup.append(count/xy.ROUTE['counts'])
        coords.append(total/count.clamp_min(1)[:,None])
    occ=torch.stack(occup).cuda()
    coverage=(w*occ[...,None]).sum(1)
    xyz=torch.bmm((w*occ[...,None]).transpose(1,2),torch.stack(coords).cuda())/coverage.clamp_min(1e-12)[...,None]
    inputs=(member,g,xyz,coverage)
    assert all(torch.isfinite(x).all() for x in inputs)
    if save:core.atomic_torch(dest,dict(ids=ids.tolist(),inputs=[x.cpu() for x in inputs]))
    return blocks,inputs,ids


def step(a,net,pixel,opt,loss,p,row,obs,arm):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    opt.zero_grad(set_to_none=True)
    blocks,inp,ids=obs
    with old.autocast(): states=net(blocks,inp,ids,arm)
    grad=torch.zeros_like(states); terms=[]
    selected=old.targets(row)
    for j,i,rgb,mask in selected:
        c=states[j].detach().requires_grad_()
        with old.autocast():z=old.decode(a,pixel,old.detail(a,old.frame(p,row,i,rgb)),c)
        gt=torch.from_numpy(core.image(mask,'L')>=128).cuda()
        v=loss([z],gt[None]); assert torch.isfinite(v).all()
        (v.sum()/len(selected)).backward()
        grad[j]=c.grad;terms.append(v.detach())
    states.backward(grad)
    gs={k:float(x.grad.float().norm()) for k,x in dict(phi=net.phi[0].weight,
        first=net.layers[0].qkv.weight,last=net.layers[-1].qkv.weight,pixel=pixel[0].weight).items()}
    assert all(x.grad is None for x in a.parameters())
    torch.nn.utils.clip_grad_norm_([*net.parameters(),*pixel.parameters()],1.,error_if_nonfinite=True)
    opt.step();torch.cuda.synchronize()
    bce,dice=torch.stack(terms).mean(0).tolist()
    return dict(seconds=time.monotonic()-t,frames=len(ids),supervised=len(selected),bce=bce,dice=dice,
                gradients=gs,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


@torch.no_grad()
def predict(a,group,net,pixel,p,row,arm):
    blocks,inp,ids=observation(group,p,row)
    pred=[]; truth=[]; keys=[]
    with old.autocast():
        states=net(blocks,inp,ids,arm)
        for j,i,rgb,mask in old.targets(row):
            pred.append(old.decode(a,pixel,old.detail(a,old.frame(p,row,i,rgb)),states[j]).cpu().numpy())
            truth.append(core.image(mask,'L')>=128);keys.append(i)
    return dict(z=np.stack(pred),gt=np.stack(truth),frame=np.array(keys))


def smoke(a,group,pixel,p,cfg,loss):
    rows=sorted(p['sets']['train'],key=lambda r:len(r['frames']))
    report=[]
    for row in (rows[len(rows)//2],rows[-1]):
        t=time.monotonic()
        obs=observation(group,p,row,False); blocks,inp,ids=obs
        prep=time.monotonic()-t
        torch.manual_seed(SEEDS[0]);initial=PoolOrder().state_dict()
        net=PoolOrder().cuda()
        net.load_state_dict(initial)
        with torch.no_grad():
            g,xyz,cov=inp[1:]
            g=g[:4];xyz=xyz[:4];cov=cov[:4].clone();cov[0]=0;cov[:,0]=0
            l,r=[net.group_states(g,xyz,cov,ids[:4],arm,identity=True) for arm in ARMS]
            torch.testing.assert_close(l,r,atol=0,rtol=0)
            assert not l[0].any() and not l[:,0].any()
            test=g.clone();test[2,1]+=1
            for arm in ARMS:
                y=net.group_states(g,xyz,cov,ids[:4],arm)
                yy=net.group_states(test,xyz,cov,ids[:4],arm)
                assert (y[1]-yy[1]).abs().max()>0
                assert torch.isfinite(y).all() and not y[0].any()
        for arm in ARMS:
            net.load_state_dict(initial);head=deepcopy(pixel)
            opt=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
            r=step(a,net,head,opt,loss,p,row,obs,arm)
            assert all(np.isfinite(v) and v>0 for v in r['gradients'].values())
            r.update(arm=arm,video=row['id'],prep_seconds=prep,identity_max_diff=0,
                     parameters=sum(x.numel() for x in [*net.parameters(),*head.parameters()]))
            report.append(r);print('SMOKE',r,flush=True)
            del opt,head
            torch.cuda.empty_cache()
        del net,obs,blocks,inp,ids
    core.save(OUT/'smoke.json',dict(device=torch.cuda.get_device_name(),updates=report))


def metrics(q,threshold):
    met=xy.module('pool_pixel',xy.metrics.LOW)
    z,g=q['z'],q['gt']
    assert z.dtype==np.float32 and z.shape==g.shape and np.isfinite(z).all()
    vals=[met.score(a,b,threshold) for a,b in zip(z,g) if b.any()]
    whole=met.score(z,g,threshold)
    return dict(AP=float(np.mean([met.ap(a,b) for a,b in zip(z,g) if b.any()])) if vals else None,
                IoU=float(np.mean([v['IoU'] for v in vals])) if vals else None,
                Dice=float(np.mean([v['Dice'] for v in vals])) if vals else None,
                FPR=whole['background_FPR'],recall=whole['recall'])


def summarize(p):
    m=xy.metrics; rows=[]; sources=[]
    for seed in SEEDS:
        all_scores={}; curves={}
        for arm in ARMS:
            dest=OUT/str(seed)/arm
            def packets(split):
                for j,row in enumerate(p['sets'][split]):
                    name=f'{split}_{j:03}.npz'
                    with np.load(dest/name) as q,np.load(PRE/'FULL_ADD'/name) as base:
                        assert all(np.array_equal(q[k],base[k]) for k in ('frame','gt'))
                        assert q['frame'].tolist()==sorted(map(int,row['targets']))
                        yield row,{k:q[k] for k in ('z','gt','frame')}
            cut=m.calibrate(packets('calibration'))
            for row,q in packets('evaluation'):
                s=row['source']
                score={f'{k}_{mode}':v for mode,t in [('zero',0.),('fixed',cut['threshold'])] for k,v in metrics(q,t).items()}
                curve=m.ranking(q['z'],q['gt']);curves[arm,s]=curve
                score.update(cap_FPR=curve[0,-1],cap_recall=curve[1,-1])
                all_scores[arm,s]=score
            rows.append(dict(seed=seed,arm=arm,threshold=cut['threshold'],calibration_FPR=cut['FPR']))
        names=[r['source'] for r in p['sets']['evaluation']]
        macro={a:np.mean([curves[a,n] for n in names],axis=0) for a in ARMS}
        target=min(v[0,-1] for v in macro.values())
        for arm in ARMS:
            i=int(np.searchsorted(macro[arm][0],target+1e-12,side='right')-1)
            for n in names:
                s=all_scores[arm,n]
                s.update(matched_FPR=curves[arm,n][0,i],matched_recall=curves[arm,n][1,i])
                sources.append(dict(seed=seed,arm=arm,source=n,**s))
            next(r for r in rows if r['seed']==seed and r['arm']==arm).update(
                {k:float(np.mean([all_scores[arm,n][k] for n in names])) for k in s})
    fields=list(rows[0])[4:]
    deltas=[]
    for seed in SEEDS:
        a,b=[v for v in rows if v['seed']==seed]
        deltas.append(dict(seed=seed,**{k:b[k]-a[k] for k in fields}))
    mean=lambda rr,k:float(np.mean([r[k] for r in rr]))
    deltas.append(dict(seed='mean',**{k:mean(deltas,k) for k in fields}))
    for arm in ARMS:
        selected=[r for r in rows if r['arm']==arm]
        rows.append(dict(seed='mean',arm=arm,threshold='',calibration_FPR='',**{k:mean(selected,k) for k in fields}))
    source_delta=[]
    for seed in SEEDS:
        for n in names:
            a,b=[r for r in sources if r['seed']==seed and r['source']==n]
            source_delta.append(dict(seed=seed,source=n,**{k:b[k]-a[k] for k in fields}))
    for n in names:
        use=[r for r in source_delta if r['source']==n]
        source_delta.append(dict(seed='mean',source=n,**{k:mean(use,k) for k in fields}))
    for name,table in [('macro',rows),('sources',sources),('source_deltas',source_delta),('paired_deltas',deltas)]:
        m.write_csv(OUT/f'{name}.csv',table)
    lines=['# DiffuEraser 关系汇聚时机正式结果','','**本轮核心工作**　比较伙伴均值放在时序前或后。',
           '**实际数据流**　冻结 FULL_ADD 时序前分组 → 组对关系 → 四层共享时间编码 → 像素头。',
           '**已经验证的结果**　两种子四条件均完成。真片 FPR 未测：没有对应冻结清单。','',
           '| 种子 | 组 | Pixel AP | 零阈值前景 IoU | Dice | 召回 | 背景 FPR | 固定 IoU | 固定 FPR | 固定召回 | 匹配 FPR | 匹配召回 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['seed']} | {r['arm']} | {r['AP_zero']:.5f} | "+' | '.join(f'{r[k]:.4%}' for k in
          ('IoU_zero','Dice_zero','recall_zero','FPR_zero','IoU_fixed','FPR_fixed','recall_fixed','matched_FPR','matched_recall'))+' |')
    lines+=['','匹配 FPR 是独立集逐视频排序诊断。固定阈值来自 460 帧，独立评价 472 帧。AP、IoU 和 Dice 对正 GT 帧取均值再按来源等权；视频像素 FPR、召回按来源等权。逐来源及配对差值见 CSV；训练资源见各组 status.json。']
    (OUT/'result_card.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group()
    for flag in ('smoke','resume','plan-only'):flags.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    lock=core.exclusive_lock(OUT)
    torch.set_num_threads(4)
    p,cfg,monitor=plan()
    if args.plan_only:return
    assert torch.arange(3,device='cuda').sum().item()==3
    a,group,pixel=build()
    loss=xy.module('pool_loss',xy.HEAD/'head.py').pixel_terms
    if args.smoke:
        smoke(a,group,pixel,p,cfg,loss)
        return
    assert (OUT/'smoke.json').is_file()
    for seed in SEEDS:
        torch.manual_seed(seed)
        init=PoolOrder().state_dict()
        for arm in ARMS:
            dest=OUT/str(seed)/arm
            if dest.exists() and not args.resume:raise RuntimeError('Use --resume for existing run')
            dest.mkdir(parents=True,exist_ok=True)
            if (dest/'status.json').exists():
                assert core.read(dest/'status.json')['status']=='COMPLETE'
                continue
            net=PoolOrder().cuda();net.load_state_dict(init)
            head=deepcopy(pixel)
            opt=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=cfg['lr'],weight_decay=cfg['weight_decay'])
            records=[]; monitor_history={}; start_ep=0; wall=0.
            ckpt=sorted(dest.glob('epoch[0-9][0-9].pt'))
            if ckpt:
                cp=torch.load(ckpt[-1],weights_only=True,map_location='cpu')
                net.load_state_dict(cp['net']);head.load_state_dict(cp['head']);opt.load_state_dict(cp['opt'])
                records=cp['records'];start_ep=cp['epoch'];wall=cp['wall'];monitor_history=cp['monitor'];del cp
            started=time.monotonic()
            for epoch,order in enumerate(p['orders'],1):
                if epoch<=start_ep:continue
                net.train();head.train()
                for i in order:
                    row=p['sets']['train'][i]
                    ts=time.monotonic()
                    obs=observation(group,p,row); prep=time.monotonic()-ts
                    r=step(a,net,head,opt,loss,p,row,obs,arm)
                    del obs
                    r.update(epoch=epoch,video=row['id'],input_seconds=prep,step=len(records)+1)
                    records.append(r)
                    print(seed,arm,f'epoch {epoch}/3 update {len(records)}/735',row['id'],r,flush=True)
                net.eval();head.eval()
                seen=[]
                for row in monitor:
                    val=predict(a,group,net,head,p,row,arm)
                    assert val['frame'].tolist()==sorted(map(int,row['targets']))
                    seen.append(dict(source=row['source'],frames=val['frame'].tolist(),
                                     gt_sha256=__import__('hashlib').sha256(val['gt'].tobytes()).hexdigest(),**metrics(val,0.)))
                monitor_history[str(epoch)]=seen
                print('TRAIN_MONITOR',seed,arm,epoch,seen,flush=True)
                core.atomic_torch(dest/f'epoch{epoch:02}.pt',dict(epoch=epoch,net=net.state_dict(),head=head.state_dict(),
                    opt=opt.state_dict(),records=records,monitor=monitor_history,wall=wall+time.monotonic()-started))
                core.save(dest/'updates.json',records);core.save(dest/'monitor.json',monitor_history)
            assert len(records)==735 and sum(r['supervised'] for r in records)==5880
            net.eval();head.eval()
            for split in ('calibration','evaluation'):
                for j,row in enumerate(p['sets'][split]):
                    val=predict(a,group,net,head,p,row,arm)
                    np.savez(dest/f'{split}_{j:03}.npz',**val)
                    print(seed,arm,split,row['id'],len(val['frame']),flush=True)
            core.save(dest/'status.json',dict(status='COMPLETE',updates=735,supervised=5880,
                seconds=wall+time.monotonic()-started,allocated=max(r['allocated'] for r in records),
                reserved=max(r['reserved'] for r in records),parameters=sum(v.numel() for v in [*net.parameters(),*head.parameters()])))
            del net,head,opt
            torch.cuda.empty_cache()
    summarize(p)
    core.save(OUT/'status.json',dict(status='COMPLETE',exit_code=0))


if __name__=='__main__':main()
