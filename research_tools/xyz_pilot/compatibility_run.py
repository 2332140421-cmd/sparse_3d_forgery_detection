"""DiffuEraser LOCAL / COMPAT_C entry. Keep all observed frames in C."""
import argparse
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import random
import subprocess
import time

from PIL import Image
import numpy as np
import torch

from . import relation_pool_run as old
from .compatibility_model import Model, grid_mask, paired_loss
from .wide_block_prepare import DATA, check
from .ainpaint_spatial import normalize_pad, token_grid

core, xy = old.core, old.xy
OUT = old.OUT.parent / 'pvst_diffueraser_forensic_compatibility_v1'
PARENT = old.OUT.parent / 'pvst_diffueraser_normal_relation_v1'
ARMS = ('LOCAL', 'COMPAT_C')
REV = 'ae54475df6f41a491d7615100feb19263dec13f7'
TRUFOR = OUT/'TruFor'
WEIGHT = '51c153596efecdfc9bdff1b961d63855b943e6a8fd37083cc7499e60b36dd8bf'
SEEDS = (17,29)

def extractor(device):
    rev = subprocess.check_output(['git','-C',str(TRUFOR),'rev-parse','HEAD'],text=True).strip()
    assert rev == REV
    path=TRUFOR/'TruFor_train_test'
    weight=path/'pretrained_models/noiseprint++/noiseprint++.th'
    assert core.digest(weight)==WEIGHT
    src=path/'lib/models/DnCNN.py'
    saved=subprocess.check_output(['git','-C',str(TRUFOR),'show',f'{REV}:TruFor_train_test/lib/models/DnCNN.py'])
    assert saved == src.read_bytes()
    spec=spec_from_file_location('official_noiseprint_pp',src)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    model=module.make_net(3,[3]*17,[64]*16+[1],[False]+[True]*15+[False],
                          ['relu']*16+['linear'],[1]*17,bn_momentum=.1,padding=1)
    model.load_state_dict(torch.load(weight,weights_only=True,map_location='cpu')['network'],strict=True)
    return model.eval().requires_grad_(False).to(device)

def plan():
    p=core.read(PARENT/'protocol.json')
    expected=core.read(PARENT/'config.json')['source_protocol']
    assert core.digest(PARENT/'protocol.json')==expected
    roles={s:{r['source'] for r in rows} for s,rows in p['sets'].items()}
    roles['protected']=set(p['protected_sources'])
    assert len(set.union(*roles.values()))==sum(map(len,roles.values()))
    selected={s:sum(len(r['targets']) for r in rows) for s,rows in p['sets'].items()}
    assert selected==dict(train=1960,calibration=460,evaluation=472)
    assert len(p['sets']['train'])==245 and len(roles['train'])==237
    split={r['clip']:(r['group'],r['prepared_split'])
           for r in core.read(DATA/'source_split_draft.json')['records']}
    frozen=OUT/'protocol.json'
    saved=core.read(frozen)['sets']['originals'] if frozen.exists() else []
    originals=[]
    for j,r in enumerate(p['sets']['train']):
        assert split[r['clip']]==(r['source'],'train')
        if saved:
            assert (saved[j]['clip'],saved[j]['source'])==(r['clip'],r['source'])
            originals.append(saved[j])
            continue
        folder=DATA/'frames/input_frames/432x240'/r['clip']
        paths={int(f.stem):f for f in folder.glob('*.png') if f.stem.isdecimal()}
        frames=[[i,str(paths[i])] for i in sorted(paths) if check(paths[i],'RGB')]
        available={i for i,_ in frames}
        target=set(map(int,r['targets']))
        keep=sorted(target & available)
        for i in sorted(target-available):
            other=available-set(keep)
            assert other
            keep.append(min(other,key=lambda j:(abs(j-i),j)))
        assert len(keep)==8
        originals.append(dict(id='authentic/'+r['clip'],clip=r['clip'],source=r['source'],
                              frames=frames,targets={str(i):None for i in sorted(keep)}))
    p['sets']['originals']=originals
    p['matched_orders']=[[('train',i) for i in order]+[('originals',i) for i in order] for order in p['orders']]
    init=xy.HEAD/'R0_MATCHED_HEAD/epoch03.pt'
    cfg=dict(prior=expected,seeds=list(SEEDS),arms=list(ARMS),epochs=3,updates=1470,
             supervised=11760,noiseprint=WEIGHT,noiseprint_commit=REV,
             dino_identity=core.digest(xy.CORE/'identity.json'),head=core.digest(init),
             code={str(f):core.digest(f) for f in (Path(__file__),Path(__file__).with_name('compatibility_model.py'))},
             mask_purity=[0,.95],lr=1e-4,weight_decay=.01)
    for fn,x in [('protocol.json',p),('config.json',cfg)]:
        path=OUT/fn
        x=json.loads(json.dumps(x))
        if path.exists():
            assert core.read(path)==x,fn
        else:
            core.save(path,x)
    return p,cfg,init

class Inputs:
    def __init__(self,p):
        self.p=p
        self.noise=None
        self.dino=None

    def frame(self,row,i,rgb):
        path=OUT/'features'/row['id']/f'{i:05}.pt'
        if path.exists():
            packet=torch.load(path,map_location='cpu',weights_only=True)
            assert packet['rgb']==rgb and packet['frame']==i
            return packet['a'],packet['n']
        image=torch.from_numpy(core.image(rgb,'RGB'))
        if self.noise is None:
            self.noise=extractor('cuda')
        with torch.no_grad():
            n=self.noise(image.cuda().permute(2,0,1)[None].float()/255)[0].cpu()
            route=(old.old.route(self.p,row,i) if not row['id'].startswith('authentic/') else
                   xy.CORE/'cache'/'real'/row['clip']/f'{i:05}.pt')
            if route.is_file():
                packet=torch.load(route,mmap=True,map_location='cpu',weights_only=True)
                assert packet['frame_index']==i and tuple(packet['work_hw'])==(240,432)
                a=packet['patch']
            else:
                if self.dino is None:
                    identity=core.read(xy.CORE/'identity.json')
                    checkpoint=Path(core.read(xy.CORE/'R0.json')['checkpoint'])
                    assert core.digest(checkpoint)==identity['checkpoint_sha256']
                    assert core.digest(core.WEIGHT)==identity['backbone_sha256']
                    visual=core.build()
                    cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
                    assert cp['epoch']==3
                    core.load_adaptation(visual,cp['adaptation_state'])
                    self.dino=visual.backbone.cuda().requires_grad_(False).eval()
                img=normalize_pad(image.cuda())
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    a=token_grid(self.dino.forward_features(img),img.shape[-2:])[0].cpu()
            assert a.shape==(1024,18,31) and n.shape==(1,240,432)
            assert torch.isfinite(a).all() and torch.isfinite(n).all()
            core.atomic_torch(path,dict(a=a,n=n,rgb=rgb,frame=i))
        return a,n

    def video(self,row):
        pair=[self.frame(row,i,rgb) for i,rgb in row['frames']]
        a,n=(torch.stack(x).cuda() for x in zip(*pair))
        ids=torch.tensor([i for i,_ in row['frames']],device='cuda')
        ix=torch.tensor([j for j,(i,_) in enumerate(row['frames']) if str(i) in row['targets']],device='cuda')
        return a,n,ids,ix

def masks(row,ids,index):
    paths=row['targets']
    return torch.stack([torch.from_numpy(core.image(paths[str(ids[j])],'L')>=128)
                        if paths[str(ids[j])] else torch.zeros(240,432,dtype=torch.bool)
                        for j in index]).cuda()

def pair_indices(gt, index, seed):
    kinds=grid_mask(gt).cpu().numpy()
    frames=index.cpu().tolist()
    rng=random.Random(seed)
    pure=[([558*t+j for j in np.flatnonzero(k==0)], [558*t+j for j in np.flatnonzero(k==1)])
          for t,k in zip(frames,kinds)]
    rows=[]
    for cross in (False,True):
        for kind in (0,1):
            candidates=[(a[0],b[kind]) for i,a in enumerate(pure) for j,b in enumerate(pure)
                        if a[0] and b[kind] and ((i!=j)==cross) and
                        (i!=j or kind==1 or len(a[0])>1)]
            if candidates:
                for _ in range(64):
                    a,b=rng.choice(candidates)
                    ia,ib=rng.choice(a),rng.choice(b)
                    while ia==ib:
                        ib=rng.choice(b)
                    rows.append([ia,ib,1-kind,int(cross)])
    return torch.tensor(rows,dtype=torch.long,device=gt.device).reshape(-1,4)

def update(model,opt,loss,inp,gt,compat,seed):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        final,local,state=model(*inp,compat)
        pix=loss(final,gt).sum()
        base=loss(local,gt).sum() if compat else pix.detach()*0
        space=time_loss=pix.detach()*0
        stats={}
        if compat:
            left,right,label,cross=pair_indices(gt,inp[-1],seed).T
            s,t=model.scores(state[-1],left,right)
            space,time_loss=paired_loss(s,label),paired_loss(t,label)
            for name,z in [('space',s),('time',t)]:
                for kind in (0,1):
                    for scope in (0,1):
                        y=z[(label==kind)&(cross==scope)].detach().float()
                        stats[f'{name}_{kind}_{scope}']=[y.numel(),float(y.sigmoid().mean()) if y.numel() else None]
        total=pix+.5*base+.1*(space+time_loss)
    assert torch.isfinite(total)
    total.backward()
    grad={k:float(v.grad.float().norm()) for k,v in model.named_parameters() if v.grad is not None}
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    return dict(pixel=float(pix.detach()),local=float(base.detach()),space=float(space.detach()),
                time=float(time_loss.detach()),pairs=stats,seconds=time.monotonic()-started,
                allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                gradients={k:grad[k] for k in grad if k in ('adapter.weight','temporal_qkv.weight',
                    'rounds.0.space.product','rounds.0.time.product','join.weight')})

def make_model(helper, init, seed):
    torch.manual_seed(seed)
    head=helper.make_head()
    head.load_state_dict(torch.load(init,map_location='cpu',weights_only=True),strict=True)
    return Model(head).cuda()

def smoke(p,cfg,init,helper):
    inputs=Inputs(p)
    train=p['sets']['train']
    longest=max(train,key=lambda r:len(r['frames']))
    eligible=[]
    for row in sorted(train,key=lambda r:len(r['frames'])):
        gt=masks(row,[i for i,_ in row['frames']],
                 [j for j,(i,_) in enumerate(row['frames']) if str(i) in row['targets']])
        if (grid_mask(gt)==1).any():
            eligible.append(row)
    row=eligible[min(4,len(eligible)-1)]
    sample=inputs.video(row)
    gt=masks(row,sample[2].tolist(),sample[3].tolist())
    model=make_model(helper,init,17)
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        a,n,ids,ix=sample
        subset=ix[:1]
        p0,l0,r0=model(a,n,ids,subset,True,trace=True)
        assert r0[4].shape==(4,558,len(ids)*8,3)
        assert torch.isfinite(r0[4]).all()
        changed=a.clone()
        other=(int(subset[0])+1)%len(ids)
        changed[other] *= -1
        p1,l1,r1=model(changed,n,ids,subset,True)
        torch.testing.assert_close(l0,l1,rtol=0,atol=0)
        target=int(subset[0])*558
        evidence_change=float((r0[0][target:target+558]-r1[0][target:target+558]).abs().max())
        time_change=float((r0[0][target:target+558,1]-r1[0][target:target+558,1]).abs().max())
        final_change=float((p0-p1).abs().max())
        assert min(evidence_change,time_change,final_change)>0
        x=torch.tensor([target],device='cuda')
        y=torch.tensor([other*558],device='cuda')
        for u,v in zip(model.scores(r0[2],x,y),model.scores(r0[2],y,x)):
            torch.testing.assert_close(u,v,atol=.02,rtol=.02)
    check={}; initial=deepcopy(model.state_dict())
    for arm in ARMS:
        model.load_state_dict(initial)
        model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        check[arm]=[update(model,opt,helper.pixel_terms,sample,gt,arm=='COMPAT_C',17) for _ in range(4)]
        print('PREFLIGHT',arm,check[arm],flush=True)
    grads=check['COMPAT_C'][0]['gradients']
    assert len(grads)==5 and all(np.isfinite(v) and v>0 for v in grads.values())
    steps=check['COMPAT_C']
    assert min(x['space']+x['time'] for x in steps[1:]) < steps[0]['space']+steps[0]['time']
    assert min(x['pixel'] for x in steps[1:]) < steps[0]['pixel']
    model.eval()
    real=p['sets']['originals'][train.index(row)]
    inp=inputs.video(real)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        final,local,rel=model(*inp,True)
    real_check=dict(final_FPR=float((final>=0).float().mean()),local_FPR=float((local>=0).float().mean()),
                    support=float(rel[0][:,2].mean()))
    del inp,rel,final,local,sample,gt
    t=time.monotonic()
    inp=inputs.video(longest)
    inputs.dino=None
    inputs.noise=None
    torch.cuda.empty_cache()
    prep=time.monotonic()-t
    gt=masks(longest,inp[2].tolist(),inp[3].tolist())
    model.load_state_dict(initial)
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    print('MAX_QUEUE start',longest['id'],len(inp[2]),flush=True)
    extreme=update(model,opt,helper.pixel_terms,inp,gt,True,17)
    core.save(OUT/'smoke.json',dict(config=core.digest(OUT/'config.json'),device=torch.cuda.get_device_name(),
               sample=row['id'],sample_frames=len(ids),checks=check,real=real_check,extreme=extreme,
               extreme_video=longest['id'],extreme_frames=len(inp[2]),extreme_preparation=prep,
               evidence_change=evidence_change,time_change=time_change,final_change=final_change,
               parameters=sum(v.numel() for v in model.parameters())))

@torch.no_grad()
def predict(model,inputs,row,compat,trace=False):
    inp=inputs.video(row)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        final,local,rel=model(*inp,compat,trace=trace)
    gt=masks(row,inp[2].tolist(),inp[3].tolist())
    z=final.cpu().numpy()
    data=dict(frame=inp[2][inp[3]].cpu().numpy(),z=z,gt=gt.cpu().numpy())
    if rel is not None:
        left,right,label,cross=pair_indices(gt,inp[3],17).T
        with torch.autocast('cuda',dtype=torch.bfloat16):
            sp,tm=model.scores(rel[2],left,right)
        data.update(local=local.cpu().numpy(),evidence=rel[0].reshape(-1,18,31,3)[inp[3]].cpu().numpy(),
                    references=rel[1].cpu().numpy(),context_frames=inp[2].cpu().numpy(),
                    pair_left=left.cpu().numpy(),pair_right=right.cpu().numpy(),
                    pair_label=label.cpu().numpy(),pair_cross=cross.cpu().numpy(),
                    pair_space=sp.float().cpu().numpy(),pair_time=tm.float().cpu().numpy())
        if trace:
            data.update(trace_query=rel[3].cpu().numpy(), trace_scores=rel[4].cpu().numpy(),
                        reference_confidence=rel[5].cpu().numpy())
    return data

def write_packet(path,data):
    f=path.with_suffix('.tmp')
    with f.open('wb') as stream:
        np.savez(stream,**data)
    f.replace(path)

def train(p,cfg,init,helper,resume):
    inp=Inputs(p)
    for seed in SEEDS:
        for arm in ARMS:
            dest=OUT/str(seed)/arm
            if dest.exists() and not resume:
                raise RuntimeError('Use --resume for an existing run')
            dest.mkdir(parents=True,exist_ok=True)
            if (dest/'complete.json').exists():
                continue
            model=make_model(helper,init,seed)
            compat=arm=='COMPAT_C'
            opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
            records=[]; first=0
            checkpoints=sorted(dest.glob('epoch*.pt'))
            if checkpoints:
                cp=torch.load(checkpoints[-1],weights_only=True,map_location='cpu')
                model.load_state_dict(cp['model'])
                opt.load_state_dict(cp['opt'])
                torch.set_rng_state(cp['rng'])
                torch.cuda.set_rng_state(cp['cuda'])
                first=cp['epoch']
                records=cp['records']
                del cp
            for epoch,order in enumerate(p['matched_orders'],1):
                if epoch<=first:continue
                model.train()
                for split,i in order:
                    row=p['sets'][split][i]
                    start=time.monotonic()
                    data=inp.video(row)
                    prep=time.monotonic()-start
                    if compat and len(data[2])>=250:
                        inp.dino=None
                        inp.noise=None
                        torch.cuda.empty_cache()
                    gt=masks(row,data[2].tolist(),data[3].tolist())
                    result=update(model,opt,helper.pixel_terms,data,gt,compat,seed+len(records))
                    records.append(dict(epoch=epoch,video=row['id'],supervised=len(gt),prepare=prep,**result))
                    print(seed,arm,epoch,len(records),row['id'],result,flush=True)
                    del data,gt
                model.eval()
                monitor=predict(model,inp,p['sets']['calibration'][0],compat)
                print('MONITOR',old.metrics(monitor,0.),flush=True)
                write_packet(dest/f'monitor{epoch:02}.npz',monitor)
                core.atomic_torch(dest/f'epoch{epoch:02}.pt',dict(model=model.state_dict(),opt=opt.state_dict(),
                    rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),epoch=epoch,records=records))
                core.save(dest/'updates.json',records)
            assert len(records)==cfg['updates'] and sum(r['supervised'] for r in records)==cfg['supervised']
            model.eval()
            for split in ('calibration','evaluation'):
                for j,row in enumerate(p['sets'][split]):
                    path=dest/f'{split}_{j:03}.npz'
                    if not path.exists():
                        trace=split=='evaluation' and j==0 and compat
                        q=predict(model,inp,row,compat,trace=trace)
                        write_packet(path,q)
                        if trace:
                            frame=int(q['frame'][0])
                            rgb=core.image(dict(row['frames'])[frame],'RGB')
                            def panel(x):
                                return np.repeat(np.asarray(Image.fromarray(np.uint8(x.clip(0,1)*255))
                                    .resize((432,240),Image.Resampling.NEAREST))[...,None],3,axis=-1)
                            def prob(x):
                                return 1/(1+np.exp(-np.clip(x,-30,30)))
                            images=[rgb,panel(q['gt'][0]),panel(prob(q['local'][0])),
                                    panel(q['evidence'][0,:,:,0]),panel(q['evidence'][0,:,:,1]),
                                    panel(prob(q['z'][0]))]
                            Image.fromarray(np.concatenate(images,axis=1)).save(dest/'fixed_preview.png')
                    print(seed,arm,split,j,row['id'],flush=True)
            core.save(dest/'complete.json',dict(updates=len(records),supervised=sum(r['supervised'] for r in records)))
            del model,opt
            torch.cuda.empty_cache()

def report(p):
    records, sources, pair_records = [], [], []
    met=xy.metrics
    for seed in SEEDS:
        curves={}; values={}
        for arm in ARMS:
            dest=OUT/str(seed)/arm
            def packets(split):
                for i,row in enumerate(p['sets'][split]):
                    name=f'{split}_{i:03}.npz'
                    with np.load(dest/name) as q,np.load(PARENT/'LOC_ONLY'/name) as prior:
                        assert all(np.array_equal(q[k],prior[k]) for k in ('frame','gt'))
                        yield row,{k:q[k] for k in ('frame','gt','z')}
            cutoff=met.calibrate(packets('calibration'))
            selected={}
            for row,q in packets('evaluation'):
                score=old.metrics(q,cutoff['threshold'])
                _, tp, fp=met.score_groups(q['z'],q['gt'])
                t,f=np.r_[0,np.cumsum(tp)],np.r_[0,np.cumsum(fp)]
                for pct in (.005,.01):
                    k=np.searchsorted(f,pct*f[-1],side='right')-1
                    k=np.searchsorted(t,t[k])
                    score.update({f'FPR_cap_{pct}':float(f[k]/f[-1]),f'recall_cap_{pct}':float(t[k]/t[-1])})
                curve=met.ranking(q['z'],q['gt'])
                if arm=='COMPAT_C':
                    from sklearn.metrics import average_precision_score
                    i=len(selected)
                    with np.load(dest/f'evaluation_{i:03}.npz') as saved:
                        for name in ('space','time'):
                            for scope in (0,1):
                                use=saved['pair_cross']==scope
                                y,z=saved['pair_label'][use],saved[f'pair_{name}'][use]
                                pair_records.append(dict(seed=seed,source=row['source'],branch=name,
                                    scope='cross' if scope else 'same',n=len(y),positives=int(y.sum()),
                                    AP=float(average_precision_score(y,z)) if y.size and 0<y.sum()<len(y) else None,
                                    score_neg=float(z[y==0].mean()) if (y==0).any() else None,
                                    score_pos=float(z[y==1].mean()) if (y==1).any() else None))
                curves[arm,row['source']]=curve
                selected[row['source']]=score
            values[arm]=selected
            records.append(dict(seed=seed,arm=arm,threshold=cutoff['threshold'],calibration_FPR=cutoff['FPR']))
        mean_curve={arm:np.mean([v for (a,_),v in curves.items() if a==arm],axis=0) for arm in ARMS}
        target=min(v[0,-1] for v in mean_curve.values())
        for arm,record in zip(ARMS,records[-2:]):
            index=int(np.searchsorted(mean_curve[arm][0],target+1e-12,side='right')-1)
            for source,s in values[arm].items():
                s.update(zip(('matched_FPR','matched_recall'),curves[arm,source][:,index]))
                sources.append(dict(seed=seed,arm=arm,source=source,**s))
            record.update({k:float(np.mean([s[k] for s in values[arm].values()])) for k in s})
    metrics=[k for k in records[0] if k not in ('arm','seed','threshold','calibration_FPR')]
    for arm in ARMS:
        rows=[v for v in records if v['arm']==arm]
        records.append(dict(seed='mean',arm=arm,threshold='',calibration_FPR='',
                            **{k:float(np.mean([v[k] for v in rows])) for k in metrics}))
    met.write_csv(OUT/'macro.csv',records)
    met.write_csv(OUT/'sources.csv',sources)
    met.write_csv(OUT/'pair_metrics.csv',pair_records)
    deltas=[]
    for seed in SEEDS:
        pairs={row['source']:row for row in sources if row['seed']==seed and row['arm']==ARMS[0]}
        for row in sources:
            if row['seed']==seed and row['arm']==ARMS[1]:
                base=pairs[row['source']]
                deltas.append(dict(seed=seed,source=row['source'],**{k:row[k]-base[k] for k in metrics}))
    met.write_csv(OUT/'source_deltas.csv',deltas)
    lines=['# DiffuEraser 时空取证兼容性 C','','**本轮核心改动**　比较纯局部定位与显式空间／时间兼容监督。','',
           '**实际链路**　冻结 DINO＋Noiseprint++ → 原生 XY 状态 → 局部头或四轮稀疏关系 → 像素。','',
           '**已验证结果**　两种子正式结果如下。阈值取自 460 帧，评价为 472 帧。真片 FPR 未独立评价。','',
           '| 种子 | 条件 | AP | IoU | Dice | 固定 FPR | 固定召回 | 匹配 FPR | 匹配召回 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['seed']} | {r['arm']} | {r['AP']:.5f} | " + ' | '.join(f'{r[k]:.4%}' for k in
            ('IoU','Dice','FPR','recall','matched_FPR','matched_recall'))+' |')
    lines+=['','各来源差值见 source_deltas.csv。成对代理的同帧／跨帧 AP、分数分布与数量见 pair_metrics.csv。',
            '代理标签用于区分编辑归属。主结果评估整套兼容 C 及其监督。']
    (OUT/'result_card.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    group=arg.add_mutually_exclusive_group()
    for flag in ('smoke','plan-only','resume','report-only'):
        group.add_argument('--'+flag,action='store_true')
    args=arg.parse_args()
    lock=core.exclusive_lock(OUT)
    torch.set_num_threads(4)
    p,cfg,init=plan()
    if args.plan_only:return
    if args.report_only:
        report(p)
        return
    if not args.smoke:
        assert (OUT/'smoke.json').is_file(), 'Real GPU preflight incomplete'
        assert core.read(OUT/'smoke.json')['config']==core.digest(OUT/'config.json')
    helper=xy.module('compatibility_head',xy.HEAD/'head.py')
    if args.smoke:
        smoke(p,cfg,init,helper)
    else:
        train(p,cfg,init,helper,args.resume)
        report(p)

if __name__=='__main__':
    main()
