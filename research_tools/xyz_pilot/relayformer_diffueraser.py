"""Bounded Relay-ViT adaptation preflight; no formal training entry."""
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

BASE=Path('/media/njupt/8FCD3869E2FAB06F/chenyh')
DER=BASE/'data/sparse_3d_forgery_detection/derived'
OUT=DER/'pvst_diffueraser_relayformer_preparation_v1'
UP=OUT/'dependencies/RelayFormer'
WEIGHT=OUT/'dependencies/video.pth'
SHA='215213750dd0c5fdfedb50626e1ae98790a1651e70a205e22aab1e87883351d2'
CLIP=5
SIZE=512


def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def contiguous(ids):
    out=[]
    for i in sorted(ids):
        if not out or i!=out[-1][-1]+1:out.append([])
        out[-1].append(i)
    return out


def inventory():
    parent=DER/'pvst_ainpaint_diffueraser_wide_block_v1/protocol.json'
    expected=digest(parent)
    assert all(digest(DER/n/'protocol.json')==expected for n in (
        'pvst_ainpaint_diffueraser_group_interaction_v1','pvst_diffueraser_relation_pool_order_v1'))
    p=read(parent)
    roles={s:{r['source'] for r in rows} for s,rows in p['sets'].items()}
    roles['protected']=set(p['protected_sources'])
    from itertools import combinations
    assert all(a.isdisjoint(b) for a,b in combinations(roles.values(),2))
    tables={}
    for split,rows in p['sets'].items():
        stats=Counter();lengths=[]
        for row in rows:
            frames=dict(row['frames'])
            assert len(frames)==len(row['frames']) and all(Path(f).is_file() for f in frames.values())
            masks={int(i):s for i,s in row['targets'].items()}
            assert set(masks)<=set(frames)
            # Exact integer stem lookup, independent of archive zero padding.
            folder=Path(next(iter(masks.values()))).parent
            if split=='train':
                found={}
                for f in sorted(folder.glob('*.png')):
                    if f.stem.isdecimal():
                        i=int(f.stem)
                        assert i not in found
                        found[i]=str(f)
                assert all(found[i]==f for i,f in masks.items())
                masks={i:f for i,f in found.items() if i in frames}
            decoded={}
            for i,f in masks.items():
                try:
                    with Image.open(f) as im:
                        assert im.size==(432,240)
                        im.load()
                except (OSError,AssertionError):
                    assert split=='train' and str(i) not in row['targets'], f
                    stats['invalid_mask']+=1
                    continue
                decoded[i]=f
            row['relay_masks']=decoded
            row['starts']=[x[i] for x in contiguous(decoded) for i in range(len(x)-CLIP+1)]
            if split=='train':assert row['starts'],row['id']
            stats.update(context=len(frames),legal_masks=len(decoded),starts=len(row['starts']),
                         holes=max(frames)-min(frames)+1-len(frames),target=len(row['targets']))
            lengths.append(len(frames))
        tables[split]=dict(videos=len(rows),sources=len(roles[split]),min_frames=min(lengths),max_frames=max(lengths),**stats)
    assert [tables[k]['target'] for k in ('calibration','evaluation')]==[460,472]
    save(OUT/'protocol.json',p);save(OUT/'inventory.json',dict(original_sha256=expected,splits=tables,protected_sources=len(roles['protected'])))
    print(tables,flush=True)
    return p,tables


def official():
    # Only replace the registry decorator, unused by this direct model entry.
    sys.path.insert(0,str(UP))
    reg=types.ModuleType('IMDLBenCo.registry')
    reg.MODELS=types.SimpleNamespace(register_module=lambda:lambda cls:cls)
    pkg=types.ModuleType('IMDLBenCo');pkg.registry=reg
    sys.modules['IMDLBenCo']=pkg;sys.modules['IMDLBenCo.registry']=reg
    mod=importlib.import_module('models.RelayFormer')
    aug=importlib.import_module('datasets.hybrid_dataset')
    return mod,aug


def model_init(mod):
    # The complete official state supplies the backbone; do not auto-download
    # a second initializer. Constructor shim suppresses only the redundant load.
    cls=mod.RelayFormer
    class FullCheckpoint(cls):
        def _load_vit_checkpoint(self,path):pass

        def _batched_global_attention(self,relays,infos,block,**kw):
            if not self.frame_only or all(x['clip_len']==1 for x in infos):
                return super()._batched_global_attention(relays,infos,block,**kw)
            if len(infos)!=1:raise ValueError('preflight uses one clip per invocation')
            info=infos[0]; x=relays[0]
            pos=mod.build_4d_position_ids(info['clip_len'],info['valid'],self.grid_size,self.tpp,x.device)
            t=pos[0,0]
            mask=x.new_zeros(1,1,len(t),len(t)).masked_fill((t[:,None]!=t[None,:])[None,None],-torch.inf)
            y=block(x,use_lora=1,attn_mask=mask,position_ids_4d=pos)
            return [y.view(info['num_patches'],self.tpp,-1)]
    m=FullCheckpoint(input_size=512,vit_pretrain_path='loaded from verified full state',tokens_per_patch=2,
          grid_size=2,patch_size=272,feature_patch_size=17,edge_lambda=2)
    assert digest(WEIGHT)==SHA
    # Checkpoint may store argparse metadata; no arbitrary pickle globals.
    from argparse import Namespace
    with torch.serialization.safe_globals([Namespace]):
        cp=torch.load(WEIGHT,map_location='cpu',weights_only=True,mmap=True)
    m.load_state_dict(cp['model'],strict=True)
    m.frame_only=False
    return m


def make_transform(aug,train):
    d=aug.MixedImageVideoDataset.__new__(aug.MixedImageVideoDataset)
    d.is_padding=False;d.output_size=(SIZE,SIZE);d.split='train' if train else 'test'
    d._setup_transforms(None,None)
    return d


def batch(row,ids,tr,aug,labels):
    frames=dict(row['frames']);masks=row['relay_masks']
    xs=[];ys=[];orig=[];replay=None
    for i in ids:
        with Image.open(frames[i]) as image:
            assert image.size==(432,240)
            im=np.array(image.convert('RGB'))
        orig.append(im)
        if labels:
            with Image.open(masks[i]) as image:
                assert image.size==(432,240)
                raw=np.array(image.convert('L'))
            gt=(raw>127).astype(np.uint8)
        else:gt=np.zeros((240,432),np.uint8)
        if tr.video_data_transform:
            if replay is None:replay=tr.video_data_transform(image=im,mask=gt)['replay']
            item=aug.A.ReplayCompose.replay(replay,image=im,mask=gt)
            im,gt=item['image'],item['mask']
        # Use official resize but pass GT as a mask, not as an image.
        item=tr.video_before_trans(image=im,mask=gt)
        item=tr.video_base_transform(image=item['image'],mask=item['mask'])
        xs.append(item['image']);ys.append(item['mask'].float())
    x,y=torch.stack(xs),torch.stack(ys)[:,None]
    assert y.shape==(len(ids),1,SIZE,SIZE) and bool(((y==0)|(y==1)).all())
    return x,y,orig


def run(m,x,mask=None,edge=None):
    return m(x,origin_shape=torch.tensor([[SIZE,SIZE]]),clip_len=torch.tensor([len(x)]),
             mask=mask,edge_mask=edge)


def logits(m,x):
    # Capture official decoder logits before the public sigmoid, without
    # passing a segmentation label to inference.
    values=[]
    orig=m.assemble_and_decode
    def capture(*args,**kwargs):
        z=orig(*args,**kwargs);values.append(z);return z
    from unittest.mock import patch
    with patch.object(m,'assemble_and_decode',capture):run(m,x)
    return values[0]


def seed(i):
    random.seed(i);np.random.seed(i);torch.manual_seed(i);torch.cuda.manual_seed_all(i)


@torch.no_grad()
def full_eval(m,row,tr,aug):
    masks=row['relay_masks']; result={}; durations=[]
    # Preserve paper-release non-overlap; score short tail once and never
    # stitch missing raw frame IDs. Parallel frames always have one vote.
    for seg in contiguous(dict(row['frames'])):
        for q in range(0,len(seg),CLIP):
            ids=seg[q:q+CLIP];x,y,orig=batch(row,ids,tr,aug,False)
            start=time.monotonic()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=logits(m,x.cuda())
            z=F.interpolate(z.float(),size=(240,432),mode='bilinear',align_corners=False)[:,0].cpu().numpy()
            durations.append(time.monotonic()-start)
            for j,i in enumerate(ids):
                if i not in masks:continue
                with Image.open(masks[i]) as image:g=np.array(image.convert('L'))>127
                assert i not in result and z[j].shape==g.shape
                result[i]=(z[j],g,orig[j])
    assert set(result)==set(masks)
    return result,sum(durations)


def smoke(p,mod,aug):
    assert torch.cuda.is_available(), 'CUDA unavailable; GPU preflight required'
    print('CUDA',torch.cuda.get_device_name(),flush=True)
    seed(42)
    m=model_init(mod)
    initial={k:v.detach().clone() for k,v in m.state_dict().items()}
    m.cuda()
    train=make_transform(aug,True);test=make_transform(aug,False)
    edge_gen=aug.EdgeMaskGenerator(7).cuda()
    rows=sorted(p['sets']['train'],key=lambda r:len(r['frames']))
    pick=[rows[len(rows)//2], rows[-1]]
    batches=[]
    for row in pick:
        start=random.Random(42).choice(row['starts'])
        ids=list(range(start,start+CLIP))
        seed(42)
        t=time.monotonic();x,y,_=batch(row,ids,train,aug,True)
        batches.append((row,ids,x,y,time.monotonic()-t))
    evalrow=min(p['sets']['evaluation'],key=lambda r:len(r['frames']))
    ids=next(s[:CLIP] for s in contiguous(dict(evalrow['frames'])) if len(s)>=CLIP)
    sample=batch(evalrow,ids,test,aug,False)[0].cuda()
    m.eval()
    sensitivity={}
    with torch.no_grad():
        m.frame_only=False; one=logits(m,sample[:1])
        m.frame_only=True; alt=logits(m,sample[:1])
        torch.testing.assert_close(one,alt,atol=0,rtol=0)
        swapped=sample.clone();swapped[1:]=sample[1:].flip(0)
        for arm in (True,False):
            m.frame_only=arm
            z=logits(m,sample)[0]
            zz=logits(m,swapped)[0]
            diff=(z-zz).abs()
            sensitivity[str(arm)]=dict(max=float(diff.max()),mean=float(diff.mean()))
            if arm:torch.testing.assert_close(z,zz,atol=3e-5,rtol=2e-5)
            else:assert float(diff.max())>1e-4
    updates=[];evals={}
    from sklearn.metrics import average_precision_score
    for arm in (True,False):
        m.load_state_dict(initial,strict=True)
        name='RELAY_FRAME_ONLY' if arm else 'RELAY_VIDEO'
        m.frame_only=arm;m.train();seed(42)
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.05)
        for row,ids,x,y,io in batches:
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
            yy=y.cuda();edge=edge_gen(yy)[:,None]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                res=run(m,x.cuda(),yy,edge)
            loss=res['backward_loss'];assert torch.isfinite(loss);loss.backward()
            gn={}
            for k,testkey in [('local','qkv_lora_loc'),('global','qkv_lora_glo'),('head','mask_decoder.input_proj.weight')]:
                vals=[v.grad.float().norm().item() for n,v in m.named_parameters() if testkey in n and v.grad is not None]
                assert vals and all(np.isfinite(vals)) and max(vals)>0
                gn[k]=max(vals)
            opt.step();torch.cuda.synchronize()
            r=dict(arm=name,video=row['id'],video_frames=len(row['frames']),ids=ids,supervised=len(ids),load_s=io,
                  seconds=time.monotonic()-t,loss=float(loss.detach()),gradients=gn,
                  allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
            updates.append(r);print('UPDATE',r,flush=True)
            del res,loss
        del opt
        m.eval()
        packets,dt=full_eval(m,evalrow,test,aug)
        preview=[]
        aps=[]
        for i,(z,g,rgb) in packets.items():
            assert np.isfinite(z).all()
            if g.any():aps.append(average_precision_score(g.ravel(),z.ravel()))
            if i in sorted(packets)[::max(1,len(packets)//3)][:3]:
                prob=(255/(1+np.exp(-np.clip(z,-30,30)))).astype(np.uint8)
                preview.append(np.concatenate([rgb,np.repeat((255*g).astype(np.uint8)[...,None],3,2),np.repeat(prob[...,None],3,2)],1))
        Image.fromarray(np.concatenate(preview,0)).save(OUT/f'{name}_preview.png')
        keys=sorted(packets)
        np.savez(OUT/f'{name}_preflight_eval.npz',frame=keys,z=np.stack([packets[i][0] for i in keys]),
                 gt=np.stack([packets[i][1] for i in keys]))
        evals[name]=dict(frames=len(keys),clip=evalrow['id'],seconds=dt,positive_ap=float(np.mean(aps)) if aps else None)
        print('EVAL',name,evals[name],flush=True)
    save(OUT/'smoke.json',dict(gpu=torch.cuda.get_device_name(),sensitivity=sensitivity,single_frame_max=0,
          updates=updates,evaluation=evals,parameters=sum(v.numel() for v in m.parameters()),
          trainable=sum(v.numel() for v in m.parameters() if v.requires_grad)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory-only',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.inventory_only or not (OUT/'protocol.json').exists():p,t=inventory()
    else:
        p=read(OUT/'protocol.json')
        for rows in p['sets'].values():
            for row in rows:row['relay_masks']={int(k):v for k,v in row['relay_masks'].items()}
    if not args.inventory_only:smoke(p,*official())


if __name__=='__main__':main()
