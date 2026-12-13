"""Train FRAME_MSFCL only; reuse existing LOCAL and VIDEO results."""
import argparse
from copy import deepcopy
from pathlib import Path
import random
import time
from unittest.mock import patch

import numpy as np
import torch

from . import compatibility_v2_run as v2
from . import expanded_v2 as expanded
from .msfcl_frame import FrameMSFCL

core,xy=v2.core,v2.xy
PARENT=v2.OUT
OUT=PARENT.parent/'pvst_diffueraser_msfcl_frame_vs_video_v1'
ORIGINAL_MAKE=v2.make
ORIGINAL_PAIRS=v2.v1.pair_indices


def pairs(gt,index,seed):
    # Same number and balance as original 64x4, using real same-frame pairs
    # sampled with replacement instead of borrowing other frames.
    original=ORIGINAL_PAIRS(gt,torch.arange(len(gt),device=gt.device),seed)
    same=original[original[:,3]==0]
    if len(same)==0:return same
    rng=random.Random(seed)
    rows=[]
    for label in (0,1):
        valid=same[same[:,2]==label]
        if len(valid):
            rows.extend([valid[i] for i in range(len(valid))])
            rows.extend([valid[rng.randrange(len(valid))] for _ in range(128-len(valid))])
    return torch.stack(rows) if rows else same


def make(seed,compat=True):
    full=ORIGINAL_MAKE(seed,True)
    frame=FrameMSFCL(full.base,True).cuda()
    frame.load_state_dict(full.state_dict(),strict=True)
    return frame


def parameters(model):
    return dict(total=sum(x.numel() for x in model.parameters()),
                trainable=sum(x.numel() for x in model.parameters() if x.requires_grad))


def plan():
    p=core.read(PARENT/'protocol.json')
    prior=core.read(PARENT/'config.json')
    assert all(core.digest(Path(f))==h for f,h in prior['code'].items())
    assert core.digest(v2.A/'epoch03.pt')==prior['base_sha256']
    cfg=dict(prior=prior,protocol=core.digest(PARENT/'protocol.json'),seeds=list(v2.SEEDS),
        updates=735,supervised=5880,lr=prior['lr'],weight_decay=prior['weight_decay'],clip=prior['clip'],
        code={str(f):core.digest(f) for f in (Path(__file__),Path(__file__).with_name('msfcl_frame.py'))})
    assert [sum(len(r['targets']) for r in p['sets'][s]) for s in ('train','calibration','evaluation')]==[1960,460,472]
    for fn,value in [('config.json',cfg),('protocol.json',p)]:
        if (OUT/fn).exists():assert core.read(OUT/fn)==value
        else:core.save(OUT/fn,value)
    return p,cfg


def selected_prepare(model,p,row):
    # Reuse the exact read-only V2 cache and full video metadata. The model
    # deliberately accesses only selected frame tensors during computation.
    return v2.prepare(model,p,row)


@torch.no_grad()
def packet(model,p,row,trace=False):
    inp,detail,_=selected_prepare(model,p,row)
    with v2.old.autocast():z,local,info=v2.forward(model,inp,detail,trace=trace)
    gt=v2.gt_for(row)
    ix=torch.arange(len(gt),device='cuda')
    left,right,label,cross=pairs(gt,ix,17).T
    with v2.old.autocast():a,b=model.scores(info['descriptors'],left,right)
    result=dict(z=z.cpu().numpy(),local=local.cpu().numpy(),gt=gt.cpu().numpy(),
                frame=np.array([i for i,_ in v2.targets(row)]),context_frames=inp[2].cpu().numpy(),
                evidence=info['evidence'].cpu().numpy(),ref=info['references'].cpu().numpy(),
                pair_space=a.float().cpu().numpy(),pair_time=b.float().cpu().numpy(),
                pair_label=label.cpu().numpy(),pair_cross=cross.cpu().numpy())
    return result


def smoke(p,cfg,loss):
    row=min(p['sets']['train'],key=lambda r:len(r['frames']))
    model=make(17).eval();video=ORIGINAL_MAKE(17,True).eval()
    assert all(torch.equal(x,video.state_dict()[k]) for k,x in model.state_dict().items())
    inp,detail,prep=selected_prepare(model,p,row)
    frozen=v2.fingerprint(model.base)
    with torch.no_grad(),v2.old.autocast():
        # Exercise nonzero readout without changing the paired initial state.
        state=deepcopy(model.state_dict())
        model.relation_projection.weight.normal_(0,.001)
        z,local,info=v2.forward(model,inp,detail)
        changed=list(inp);changed[0]=inp[0].clone();changed[1]=inp[1].clone()
        target=int(inp[-1][0]);other=next(i for i in range(len(inp[2])) if i!=target)
        changed[0][other]*=-1;changed[1][other]+=1
        altered=v2.forward(model,changed,detail)[0]
        torch.testing.assert_close(z[0],altered[0],rtol=0,atol=0)
        one=(inp[0][target:target+1],inp[1][target:target+1],inp[2][target:target+1],
             inp[3][target:target+1],torch.zeros(1,dtype=torch.long,device='cuda'))
        solo=v2.forward(model,one,[detail[0]])[0]
        torch.testing.assert_close(z[0],solo[0],rtol=0,atol=0)
        model.load_state_dict(state)
    gt=v2.gt_for(row)
    model.train()
    opt=v2.optimizer(model,cfg)
    updates=[]
    index=torch.arange(len(gt),device='cuda')
    frame_input=(*inp[:-1],index)
    # The original loss obtains frame selection from its last input. The model
    # still needs original selection; use an explicit pair-only patched sampler.
    def sampled(gt,ignored,seed):return pairs(gt,index,seed)
    with patch.object(v2.v1,'pair_indices',sampled):
        for i in range(4):
            r=v2.update(model,opt,loss,inp,detail,gt,17+i,probe=i==1)
            updates.append(r);print('SMOKE',i,r,flush=True)
    assert all(np.isfinite(v) and v>0 for v in updates[1]['grad'].values())
    active=[n for n,x in model.named_parameters() if x.requires_grad and (x.grad is None or not torch.isfinite(x.grad).all() or x.grad.norm()==0)]
    assert not active,active
    assert v2.fingerprint(model.base)==frozen
    for seed in v2.SEEDS:
        cp=torch.load(PARENT/str(seed)/'COMPAT_C_V2/epoch03.pt',weights_only=True,map_location='cpu')
        full=ORIGINAL_MAKE(seed,True).eval();full.load_state_dict(cp['model'],strict=True)
        short=min(p['sets']['evaluation'],key=lambda r:len(r['frames']))
        q=v2.packet(full,p,short)
        j=p['sets']['evaluation'].index(short)
        with np.load(PARENT/str(seed)/'COMPAT_C_V2'/f'evaluation_{j:03}.npz') as ref:
            assert all(np.array_equal(q[k],ref[k]) for k in ('z','local','frame','gt'))
        del full,cp
    q=packet(model.eval(),p,row)
    score=v2.pool.metrics(q,0.)
    v2.v1.write_packet(OUT/'smoke_prediction.npz',q)
    core.save(OUT/'smoke.json',dict(config=core.digest(OUT/'config.json'),device=torch.cuda.get_device_name(),
            video=row['id'],frames=len(inp[2]),prep=prep,updates=updates,parameters=parameters(model),
            all_active_parameters_have_nonzero_grad=True,other_frame_max=0,single_frame_max=0,
            score=score,frame_candidates=[7,8],video_candidates=[len(inp[2])*8-1,len(inp[2])*8],
            frame_time_edge_span=0))


def train(p,cfg,loss,resume):
    start=time.monotonic()
    for seed in v2.SEEDS:
        dest=OUT/str(seed)/'FRAME_MSFCL'
        if dest.exists() and not resume:raise RuntimeError('Use --resume')
        dest.mkdir(parents=True,exist_ok=True)
        if (dest/'complete.json').exists():continue
        model=make(seed);opt=v2.optimizer(model,cfg);records=[];last=0
        checkpoints=sorted(dest.glob('epoch[0-9][0-9].pt'))
        if checkpoints:
            cp=torch.load(checkpoints[-1],weights_only=True,map_location='cpu')
            model.load_state_dict(cp['model'],strict=True);opt.load_state_dict(cp['opt'])
            torch.set_rng_state(cp['rng']);torch.cuda.set_rng_state(cp['cuda'])
            records=cp['records'];last=cp['epoch']
        for epoch,order in enumerate(p['orders'],1):
            if epoch<=last:continue
            model.train()
            for i in order:
                row=p['sets']['train'][i]
                inp,detail,prep=selected_prepare(model,p,row)
                n=len(row['targets'])
                with patch.object(v2.v1,'pair_indices',lambda gt,ignored,s:pairs(gt,torch.arange(n,device=gt.device),s)):
                    r=v2.update(model,opt,loss,inp,detail,v2.gt_for(row),seed+len(records))
                records.append(dict(epoch=epoch,video=row['id'],prepare=prep,supervised=n,**r))
                mean=np.mean([r['seconds']+r['prepare'] for r in records[-16:]])
                print(seed,'FRAME_MSFCL',epoch,f'{len(records)}/735',f'elapsed={time.monotonic()-start:.1f}s ETA={(735-len(records))*mean:.1f}s',r,flush=True)
                del inp,detail
            model.eval()
            q=packet(model,p,p['sets']['calibration'][0])
            v2.v1.write_packet(dest/f'monitor{epoch:02}.npz',q)
            print('MONITOR',seed,epoch,v2.pool.metrics(q,0.),flush=True)
            core.atomic_torch(dest/f'epoch{epoch:02}.pt',dict(model=model.state_dict(),opt=opt.state_dict(),
                 epoch=epoch,records=records,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
            core.save(dest/'updates.json',records)
        assert len(records)==735 and sum(x['supervised'] for x in records)==5880
        for split in ('calibration','evaluation'):
            for j,row in enumerate(p['sets'][split]):
                target=dest/f'{split}_{j:03}.npz'
                if not target.exists():v2.v1.write_packet(target,packet(model,p,row))
                print('EVAL',seed,split,row['id'],flush=True)
        manifest=core.read(expanded.OUT/'manifest.json')
        for row in manifest['expanded']:
            target=dest/f"expanded_{row['clip']}.npz"
            if not target.exists():
                inputs={'cache_routes':{f"{row['id']}/{i}":str(expanded.OUT/'features'/row['id']/f'{i:05}.pt') for i,_ in row['frames']}}
                with patch.object(v2.v1,'OUT',expanded.OUT),patch.object(v2,'OUT',expanded.OUT):
                    v2.v1.write_packet(target,packet(model,inputs,row))
        core.save(dest/'complete.json',dict(updates=735,supervised=5880))
        del model,opt
        torch.cuda.empty_cache()


def summarize(p):
    # Reuse the frozen expanded evaluator. LOCAL_V2 in this temporary adapter
    # denotes FRAME only while computing paired statistics; rename every table.
    import csv
    import json
    from . import expanded_v2 as e
    from scripts.audit_pvst_forensic_compatibility_mechanism import strata,transition,KEYS,REGIONS
    manifest=core.read(e.OUT/'manifest.json')
    oldcuts=e.thresholds()
    cuts=dict(oldcuts)
    for seed in ('17','29'):
        folder=OUT/seed/'FRAME_MSFCL'
        def packets():
            for j,row in enumerate(p['sets']['calibration']):
                with np.load(folder/f'calibration_{j:03}.npz') as q:
                    yield row,{k:q[k] for k in ('z','gt')}
        cuts[seed,'LOCAL_V2']=xy.metrics.calibrate(packets())['threshold']
    original_packet=e.old_packet
    def old_packet(seed,arm,name):
        return OUT/seed/'FRAME_MSFCL'/name if arm=='LOCAL_V2' else original_packet(seed,arm,name)
    for row in manifest['expanded']:
        for seed,arm in e.MODELS:
            dest=OUT/'predictions'/seed/arm/f"{row['clip']}.npz"
            target=OUT/seed/'FRAME_MSFCL'/f"expanded_{row['clip']}.npz" if arm=='LOCAL_V2' else e.OUT/'predictions'/seed/arm/f"{row['clip']}.npz"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():dest.symlink_to(target)
    # Exclude diagnostic local outputs of VIDEO from main matching candidates,
    # retaining precisely FRAME and VIDEO in the paired FPR calculation.
    for seed in ('17','29'):
        cuts[seed,'LOCAL_REFERENCE']=oldcuts[seed,'LOCAL_V2']
    for row in manifest['expanded']:
        for seed in ('17','29'):
            dest=OUT/'predictions'/seed/'LOCAL_REFERENCE'/f"{row['clip']}.npz"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():dest.symlink_to(e.OUT/'predictions'/seed/'LOCAL_V2'/f"{row['clip']}.npz")
    base_old_packet=old_packet
    def old_packet(seed,arm,name):
        return original_packet(seed,'LOCAL_V2',name) if arm=='LOCAL_REFERENCE' else base_old_packet(seed,arm,name)
    modes=[('base','BASE_A')]+[(s,a) for s in ('17','29') for a in ('LOCAL_V2','COMPAT_C_V2','LOCAL_REFERENCE')]
    with patch.object(e,'OUT',OUT),patch.object(e,'MODELS',modes),patch.object(e,'thresholds',lambda:cuts),patch.object(e,'old_packet',old_packet):
        e.summarize(manifest)
    region_rows=[];pixel_rows=[]
    for scope,rows in [('OLD_DEV',manifest['old']),('EXPANDED',manifest['expanded'])]:
        for j,row in enumerate(rows):
            for seed in ('17','29'):
                frame=OUT/seed/'FRAME_MSFCL'/(f'evaluation_{j:03}.npz' if scope=='OLD_DEV' else f"expanded_{row['clip']}.npz")
                video=original_packet(seed,'COMPAT_C_V2',f'evaluation_{j:03}.npz') if scope=='OLD_DEV' else e.OUT/'predictions'/seed/'COMPAT_C_V2'/f"{row['clip']}.npz"
                with np.load(frame) as a,np.load(video) as b:
                    assert all(np.array_equal(a[k],b[k]) for k in ('frame','gt'))
                    for z0,z1,g,i in zip(a['z'],b['z'],a['gt'],a['frame']):
                        x,y=z0>=cuts[seed,'LOCAL_V2'],z1>=cuts[seed,'COMPAT_C_V2']
                        key=dict(scope=scope,seed=seed,source=row['source'],clip=row['clip'],frame=int(i))
                        pixel_rows.append(dict(**key,**dict(zip(KEYS,[int(z.sum()) for z in transition(x,y,g)]))))
                        for name,mask in zip(REGIONS,strata(g)):
                            region_rows.append(dict(**key,region=name,n=int(mask.sum()),missed=int((mask&~x).sum()),
                              found=int((mask&~x&y).sum()),correct_before=int((mask&x).sum()),lost=int((mask&x&~y).sum())))
    e.write('region_metrics.csv',[]) if False else None
    for name,rows in [('region_metrics.csv',region_rows),('pixel_transitions.csv',pixel_rows)]:
        with (OUT/name).open('w') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    # Explicit comparisons to the independent historical LOCAL baseline.
    sources=e.read_csv(OUT/'sources.csv')
    extra=[]
    for scope in ('OLD_DEV','EXPANDED_ONLY','COMBINED_DEV'):
        for seed in ('17','29'):
            refs={r['source']:r for r in sources if (r['scope'],r['seed'],r['arm'])==(scope,seed,'LOCAL_REFERENCE')}
            for arm in ('LOCAL_V2','COMPAT_C_V2'):
                for row in sources:
                    if (row['scope'],row['seed'],row['arm'])!=(scope,seed,arm):continue
                    ref=refs[row['source']]
                    extra.append(dict(scope=scope,seed=seed,source=row['source'],
                        contrast=f'{arm} − LOCAL',**{k:float(row[k])-float(ref[k]) for k in
                        ('AP','IoU','FPR','recall','matched_FPR','matched_recall')}))
    with (OUT/'local_comparisons.csv').open('w') as f:
        w=csv.DictWriter(f,list(extra[0]));w.writeheader();w.writerows(extra)
    # Restore actual model names in all human-facing and machine-readable tables.
    for file in [*OUT.glob('*.csv'),OUT/'report.md',OUT/'result_card.md']:
        text=file.read_text().replace('LOCAL_V2','FRAME_MSFCL').replace('COMPAT_C_V2','VIDEO_MSFCL').replace('LOCAL_REFERENCE','LOCAL')
        file.write_text(text)
    (OUT/'report.md').write_text((OUT/'report.md').read_text()+
        '\nMSFCL 本轮为同帧与全片整体匹配训练。原 LOCAL 与 VIDEO 的历史对照保存在原 V2 和扩展评价目录。'
        'FRAME 中第二评分描述改为同帧内容注意力，参考数量与关系监督时间范围随条件变化，不能单独归因时间评分。'
        '逐区域分母与补回见 region_metrics.csv。固定阈值分别在460帧确定。\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    flags=ap.add_mutually_exclusive_group()
    for flag in ('smoke','resume','report-only'):flags.add_argument('--'+flag,action='store_true')
    args=ap.parse_args()
    lock=core.exclusive_lock(OUT)
    torch.set_num_threads(4)
    p,cfg=plan()
    if args.report_only:
        summarize(p);return
    assert torch.ones(1,device='cuda').item()==1
    loss=xy.module('frame_loss',xy.HEAD/'head.py').pixel_terms
    if args.smoke:
        smoke(p,cfg,loss);return
    assert core.read(OUT/'smoke.json')['config']==core.digest(OUT/'config.json')
    train(p,cfg,loss,args.resume)
    summarize(p)
    core.save(OUT/'status.json',dict(status='COMPLETE',exit_code=0))

if __name__=='__main__':main()
