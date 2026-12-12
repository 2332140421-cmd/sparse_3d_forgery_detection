"""CPU audit of persisted predictions/weights; no model forward."""
import csv, json, hashlib, sys, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
import torch

ROOT=Path(sys.argv[1])
OUT=Path(sys.argv[2])
OUT.mkdir(parents=True,exist_ok=True)
A=ROOT/'pvst_ainpaint_diffueraser_xy_depth_v1'
N=ROOT/'pvst_diffueraser_normal_relation_v1'
C=ROOT/'pvst_diffueraser_forensic_compatibility_v1'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name, rows):
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

from research_tools.xyz_pilot import joint_prediction_run as m
from research_tools.xyz_pilot import relation_pool_run as pool
from research_tools.xyz_pilot.compatibility_run import old, xy
p=read(N/'protocol.json')
cp=read(C/'protocol.json')
assert read(A/'protocol.json')==p
assert all(cp[k]==p[k] for k in p if k!='sets')
assert all(cp['sets'][k]==p['sets'][k] for k in p['sets'])
configs=[]
for d in (A,N,C):
    for file,h in read(d/'config.json')['code'].items():
        f=Path(file)
        configs.append(dict(experiment=d.name,file=file,match=f.is_file() and sha(f)==h))
write('source_identity.csv',configs)
def packets(d,key,split):
    for j,r in enumerate(p['sets'][split]):
        name=f'{split}_{j:03}.npz'
        with np.load(d/name) as q, np.load(N/'LOC_ONLY'/name) as ref:
            assert all(np.array_equal(q[k],ref[k]) for k in ('gt','frame'))
            assert q['frame'].tolist()==sorted(map(int,r['targets']))
            z,gt=q[key],q['gt']
            assert z.shape==gt.shape==(len(q['frame']),240,432) and np.isfinite(z).all()
            yield r,dict(z=z,gt=gt)
arms={'A':(A/'A_XY_VISUAL','z'),'LOC_ONLY':(N/'LOC_ONLY','z')}
for seed in (17,29):
    arms.update({f'{seed}_LOCAL':(C/str(seed)/'LOCAL','z'),
                 f'{seed}_C_local':(C/str(seed)/'COMPAT_C','local'),
                 f'{seed}_C_final':(C/str(seed)/'COMPAT_C','z')})
rows=[];macro=[];curves={}
for name,(d,key) in arms.items():
    cut=m.calibrate(packets(d,key,'calibration'))
    for r,q in packets(d,key,'evaluation'):
        v=pool.metrics(q,cut['threshold'])
        curves[name,r['source']]=m.ranking(q['z'],q['gt'])
        rows.append(dict(model=name,source=r['source'],threshold=cut['threshold'],cal_FPR=cut['FPR'],**v))
allcurves={name:np.mean([v for (k,_),v in curves.items() if k==name],axis=0) for name in arms}
budget=min(x[0,-1] for x in allcurves.values())
for name,curve in allcurves.items():
    idx=int(np.searchsorted(curve[0],budget+1e-12,side='right')-1)
    rs=[r for r in rows if r['model']==name]
    for r in rs:r.update(zip(('matched_FPR','matched_recall'),curves[name,r['source']][:,idx]))
    macro.append(dict(model=name,**{k:float(np.mean([r[k] for r in rs])) for k in list(rs[0])[2:]}))
write('unified_macro.csv',macro)
write('unified_sources.csv',rows)

train=[]
for split,rs in cp['sets'].items():
    if split not in ('train','originals'):continue
    pos=fore=frames=0
    for r in rs:
        for path in r['targets'].values():
            frames+=1
            if path:
                with Image.open(path) as im: n=int((np.asarray(im.convert('L'))>=128).sum())
                fore+=n;pos+=bool(n)
    train.append(dict(split=split,sources=len({r['source'] for r in rs}),videos=len(rs),
                      context=sum(len(r['frames']) for r in rs),targets=frames,positive=pos,
                      empty=frames-pos,foreground=fore,pixels=frames*432*240))
write('supervision.csv',train)

from research_tools.xyz_pilot.xy_depth_model import XYDepth
from research_tools.xyz_pilot.compatibility_model import Model
torch.set_num_threads(2)
helper=xy.module('head_audit',xy.HEAD/'head.py')
model=Model(helper.make_head())
def count(module):return sum(v.numel() for v in module.parameters())
parts=[]
for condition,obj in [('A',XYDepth()),('pool',pool.PoolOrder()),('compat',model),('FULL_ADD',old.old.WholeClipGroups())]:
    for name,module in obj.named_children():
        parts.append(dict(model=condition,module=name,parameters=count(module)))
    parts.append(dict(model=condition,module='total',parameters=count(obj)))
    parts.append(dict(model=condition,module='default_trainable',parameters=sum(v.numel() for v in obj.parameters() if v.requires_grad)))
write('parameters.csv',parts)
# Comparison of the actual tensor values on the same fixed frame from each evaluation source.
samples=[]
for row in p['sets']['evaluation']:
    frame,_=row['frames'][0]
    path=C/'features'/row['id']/f'{frame:05}.pt'
    prev=old.old.route(p,row,frame)
    q=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    old_q=torch.load(prev,weights_only=True,map_location='cpu',mmap=True)
    for k in ('a','n'):
        v=q[k].float()
        samples.append(dict(source=row['source'],frame=frame,tensor=k,shape=list(v.shape),dtype=str(q[k].dtype),
           mean=float(v.mean()),std=float(v.std()),norm=float(v.norm()),nonfinite=int((~torch.isfinite(v)).sum()),
           exact_old_patch=bool(torch.equal(q[k],old_q['patch'])) if k=='a' else ''))
write('cache_sample.csv',samples)
print('Audit complete')
base=Path('/media/njupt/8FCD3869E2FAB06F/chenyh')
r0=read(xy.CORE/'R0.json')
ck=Path(r0['checkpoint'])
w=base/'weights/dinov2/dinov2_vitl14_reg4_pretrain.pth'
assert sha(ck)==r0['checkpoint_sha256'] and sha(w)==r0['backbone_sha256']
cs=torch.load(ck,map_location='meta',weights_only=True)['adaptation_state']
bs=torch.load(w,map_location='meta',weights_only=True)
ls={k:v for k,v in cs.items() if 'lora_' in k}
assert ls
reference=torch.load(ROOT/'pvst_ainpaint_joint_width_v1/B-1024/initial.pt',map_location='meta',weights_only=True)
part={k:v for k,v in XYDepth().named_parameters() if k in reference and k.startswith(('local.','pool_score.'))}
init=ROOT/'pvst_ainpaint_r0_matched_head_v1/R0_MATCHED_HEAD/epoch03.pt'
assert sha(init)==read(C/'config.json')['head']
head_state=torch.load(init,map_location='meta',weights_only=True)
model.head.load_state_dict(head_state,strict=True,assign=True)
print('WEIGHT COUNTS',sum(v.numel() for v in bs.values()),sum(v.numel() for v in ls.values()),sum(v.numel() for v in part.values()))
write('weight_counts.csv',[dict(name=name,parameters=n) for name,n in [
    ('DINO base',sum(v.numel() for v in bs.values())),('LoRA',sum(v.numel() for v in ls.values())),
    ('A earlier initial subset',sum(v.numel() for v in part.values())),
    ('Noiseprint++',(3*64*9+64) +15*(64*64*9+128)+(64*9+1))]])
