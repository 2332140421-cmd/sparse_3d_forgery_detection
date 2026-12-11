"""Matched DiffuEraser localization with a real-prefix auxiliary objective."""
import argparse
from copy import deepcopy
from pathlib import Path
import random
import time

import numpy as np
import torch

from . import relation_pool_run as pool
from .normal_relation import Quantiles, normal_loss, pairs, soft_groups, target_change
from .wide_block_prepare import DATA, check
from .wide_block_run import frontend

old, core, xy = pool.old, pool.core, pool.xy
OUT = pool.OUT.parent / 'pvst_diffueraser_normal_relation_v1'
ARMS = ('LOC_ONLY', 'LOC_PLUS_NORMAL_REL')
LAMBDA = (0., 0.1)
SEED = 17
PREFIX = 8
LOC_MODE = 'EARLY_POOL'


def freeze(name, data):
    path = OUT / name
    if path.exists():
        if core.read(path) != data:
            raise ValueError(f'Frozen input changed: {path}')
    else:
        core.save(path, data)


def plan():
    protocol_path = pool.OUT / 'protocol.json'
    p = core.read(protocol_path)
    cfg = core.read(pool.OUT / 'config.json')
    assert core.read(pool.OUT / 'status.json')['status'] == 'COMPLETE'
    assert cfg['protocol'] == core.digest(protocol_path)
    assert cfg['full_add'] == core.digest(pool.PA)
    assert cfg['frozen_a'] == core.digest(old.CKPT)
    assert cfg['parent_config'] == core.digest(pool.PRE / 'config.json')
    assert all(core.digest(Path(f)) == h for f, h in cfg['code'].items())
    assert all(core.digest(Path(f)) == h for f, h in core.read(pool.PRE / 'config.json')['code'].items())
    assert list(p['sets']) == ['train', 'calibration', 'evaluation']
    roles = [{r['source'] for r in p['sets'][s]} for s in p['sets']]
    roles.append(set(p['protected_sources']))
    assert len(set.union(*roles)) == sum(map(len, roles))
    assert [sum(len(r['targets']) for r in rows) for rows in p['sets'].values()] == [1960, 460, 472]
    assert len(p['orders']) == 3 and all(sorted(o) == list(range(245)) for o in p['orders'])
    identity_path = xy.CORE / 'identity.json'
    identity = core.read(identity_path)
    assert core.digest(identity_path) == p['cache_core_identity_sha256']
    assert core.digest(core.PROVIDER) == core.read(xy.PRIOR / 'cache_identity.json')['provider_sha256']
    manifest = core.read(DATA / 'manifest.json')
    assert manifest['revision'] == identity['revision']
    mapping = {r['clip']: (r['group'], r['prepared_split'])
               for r in core.read(DATA / 'source_split_draft.json')['records']}
    rng = random.Random(SEED)
    by_clip = {}
    audit = {}
    for row in p['sets']['train']:
        clip = row['clip']
        assert mapping[clip] == (row['source'], 'train') and manifest['roles'][clip] == 'train'
        folder = DATA / 'frames/input_frames/432x240' / clip
        files = {int(f.stem): f for f in folder.glob('*.png') if f.stem.isdecimal()}
        starts = [i for i in sorted(files) if all(i + k in files for k in range(PREFIX + 1))]
        rng.shuffle(starts)
        windows, checked = [], {}
        for i in starts:
            ids = range(i, i + PREFIX + 1)
            for k in ids:
                if k not in checked:
                    checked[k] = check(files[k], 'RGB')
            if all(checked[k] for k in ids):
                windows.append([[k, str(files[k])] for k in ids])
                if len(windows) == 3:
                    break
        by_clip[clip] = windows
        audit[clip] = dict(files=len(files), valid_windows=len(windows), checked_bad=sum(not v for v in checked.values()))
    eligible = sorted({r['source'] for r in p['sets']['train'] if len(by_clip[r['clip']]) == 3})
    assert len(eligible) > 8
    held = sorted(rng.sample(eligible, 8))
    # This holds out auxiliary observations only. Edited localization order stays intact.
    raw = dict(windows=by_clip, relation_monitor_sources=held, audit=audit)
    files = [Path(__file__), Path(__file__).with_name('normal_relation.py')]
    config = dict(source_protocol=core.digest(protocol_path), parent_config=core.digest(pool.OUT / 'config.json'),
                  provider=core.digest(core.PROVIDER), cache_identity=core.digest(identity_path),
                  code={str(f): core.digest(f) for f in files}, seed=SEED, weights=dict(zip(ARMS, LAMBDA)),
                  prefix=PREFIX, lr=cfg['lr'], weight_decay=cfg['weight_decay'], clip=cfg['clip'],
                  audit=cfg['audit'], epochs=3, updates=735, supervised=5880,
                  planned_raw_updates=sum(len(by_clip[r['clip']]) for r in p['sets']['train']
                                          if r['source'] not in held))
    freeze('config.json', config)
    freeze('protocol.json', p)
    freeze('real_windows.json', raw)
    print('PLAN', config, flush=True)
    return p, config, raw


def raw_windows(p, raw):
    return {row['clip']: raw['windows'][row['clip']] for row in p['sets']['train']}


def prepare(p, raw, selected=None):
    windows = raw_windows(p, raw)
    pending = []
    for clip, clips in windows.items():
        if selected is not None and clip not in selected:
            continue
        rows = sorted({(i, rgb) for window in clips for i, rgb in window})
        frames = [(i, rgb) for i, rgb in rows if not raw_path(clip, i).is_file()]
        if frames:
            pending.append((clip, frames))
    total = sum(len(rows) for _, rows in pending)
    if not total:
        return 0
    started = time.monotonic()
    visual, provider = frontend()
    pack = core.Observations(OUT, visual.cuda(), provider)
    done = 0
    for clip, rows in pending:
        for i in range(0, len(rows), 8):
            batch = rows[i:i + 8]
            _, info = pack.load(dict(id=f'normal_raw/{clip}', frames=batch, targets={}))
            assert info['new_observations'] == len(batch) and not info['skipped']
            done += len(batch)
            print(f'REAL_CACHE {done}/{total} {clip}', flush=True)
    del pack, visual
    torch.cuda.empty_cache()
    print(f'REAL_CACHE generated={done} seconds={time.monotonic()-started:.2f}', flush=True)
    return done


def raw_path(clip, frame):
    return OUT / 'cache' / 'normal_raw' / clip / f'{frame:05}.pt'


@torch.no_grad()
def raw_frame(a, clip, i, rgb):
    path = raw_path(clip, i)
    f = xy.load_frame(path, rgb, i, False)
    xy_pos = f['centers'].cuda()
    # The parent dense XY grid has one content tile per native patch at every
    # time. Its keys never depend on XYZ; missing geometry stays as coverage=0.
    block_coords = torch.cat((xy_pos, torch.zeros_like(xy_pos[:, :1])), 1)
    with old.autocast():
        block = a.spatial(a.pool(f, block_coords), xy_pos, f['neighbors'].cuda())
    cache = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    xyz = cache['xyz_provider'].float().reshape(-1, 3) / xy.SCALE
    valid = cache['valid'].flatten().bool() & torch.isfinite(xyz).all(-1)
    indices = xy.ROUTE['index'][valid]
    n = torch.bincount(indices, minlength=558)
    centroid = torch.zeros(558, 3).index_add_(0, indices, xyz[valid]) / n.clamp_min(1)[:, None]
    return block, centroid.cuda(), (n / xy.ROUTE['counts']).cuda()


@torch.no_grad()
def frozen_prefix(a, groups, clip, frames):
    blocks, xyz, occupancy = (torch.stack(items) for items in zip(
        *(raw_frame(a, clip, i, rgb) for i, rgb in frames)))
    with old.autocast():
        queries = groups.queries + groups.context(blocks.mean((0, 1))).unsqueeze(0)
        inputs = soft_groups(blocks, xyz, occupancy, queries, groups.keys)
    return tuple(v.float() for v in inputs), queries


def predict_relation(net, aux, observations, ids, target_id):
    partners = pairs(16, ids.device)
    with old.autocast():
        states = net.group_states(*observations, ids, LOC_MODE)
        prediction = aux(states[-1], partners, target_id - int(ids[-1]))
    return prediction, partners


@torch.no_grad()
def held_observation(a, groups, clip, frame, queries):
    data = raw_frame(a, clip, *frame)
    with old.autocast():
        return tuple(v.float() for v in soft_groups(*(v[None] for v in data), queries, groups.keys))


def relation_terms(a, groups, net, aux, clip, window):
    prefix, queries = frozen_prefix(a, groups, clip, window[:-1])
    ids = torch.tensor([i for i, _ in window[:-1]], device='cuda')
    pred, partner = predict_relation(net, aux, prefix, ids, window[-1][0])
    target, valid = target_change(prefix, held_observation(a, groups, clip, window[-1], queries),
                                  ids, window[-1][0], partner)
    loss = normal_loss(pred, target, valid)
    y, median = target[valid], pred[valid][..., 1].detach()
    return loss, dict(real_frames=len(window), valid_pairs=int(valid.sum()),
                      target_variance=y.var(0, unbiased=False).tolist() if y.numel() else None,
                      prediction_variance=median.var(0, unbiased=False).tolist() if y.numel() else None,
                      median_mae=float((y - median).abs().mean()) if y.numel() else None,
                      unchanged_mae=float(y.abs().mean()) if y.numel() else None)


def update(a, group, net, head, aux, opt, pixel_loss, p, row, obs, window, weight, clip_norm):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    opt.zero_grad(set_to_none=True)
    blocks, inp, ids = obs
    with old.autocast():
        states = net(blocks, inp, ids, LOC_MODE)
    gradient = torch.zeros_like(states)
    selected = old.targets(row)
    terms = []
    for j, i, rgb, mask in selected:
        state = states[j].detach().requires_grad_()
        with old.autocast():
            z = old.decode(a, head, old.detail(a, old.frame(p, row, i, rgb)), state)
        gt = torch.from_numpy(core.image(mask, 'L') >= 128).cuda()
        loss = pixel_loss([z], gt[None])
        assert torch.isfinite(loss).all()
        (loss.sum() / len(selected)).backward()
        gradient[j] = state.grad
        terms.append(loss.detach())
    states.backward(gradient)
    extra = dict(real_frames=0, valid_pairs=0)
    normal = 0.
    if weight and window:
        loss, extra = relation_terms(a, group, net, aux, row['clip'], window)
        assert torch.isfinite(loss)
        (weight * loss).backward()
        normal = float(loss.detach())
    assert all(v.grad is None for v in (*a.parameters(), *group.parameters()))
    torch.nn.utils.clip_grad_norm_([*net.parameters(), *head.parameters(), *aux.parameters()],
                                   clip_norm, error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    bce, dice = torch.stack(terms).mean(0).tolist()
    return dict(bce=bce, dice=dice, normal=normal, supervised=len(selected), **extra,
                seconds=time.monotonic() - start, allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())


@torch.no_grad()
def score_video(a, group, net, head, p, row):
    blocks, inputs, ids = pool.observation(group, p, row)
    masks = row['targets']
    pred, keys = [], []
    with old.autocast():
        states = net(blocks, inputs, ids, LOC_MODE)
        for j, (i, rgb) in enumerate(row['frames']):
            if str(i) in masks:
                pred.append(old.decode(a, head, old.detail(a, old.frame(p, row, i, rgb)), states[j]).cpu().numpy())
                keys.append(i)
    # Mask access is downstream of all inference.
    truth = [core.image(masks[str(i)], 'L') >= 128 for i in keys]
    return dict(z=np.stack(pred), frame=np.asarray(keys), gt=np.stack(truth))


def smoke(a, group, pixel, p, cfg, raw, loss):
    usable = [r for r in p['sets']['train'] if raw['windows'][r['clip']]]
    row = sorted(usable, key=lambda r: len(r['frames']))[len(usable) // 2]
    start = time.monotonic()
    generated = prepare(p, raw, {row['clip']})
    cache_seconds = time.monotonic() - start
    start = time.monotonic()
    obs = pool.observation(group, p, row, save=False)
    prep_seconds = time.monotonic() - start
    window = raw['windows'][row['clip']][0]
    torch.manual_seed(SEED)
    net = pool.PoolOrder().cuda().eval()
    head = deepcopy(pixel).eval()
    aux = Quantiles().cuda().eval()
    reference = pool.predict(a, group, net, head, p, row, LOC_MODE)
    actual = score_video(a, group, net, head, p, row)
    for field in ('frame', 'gt', 'z'):
        np.testing.assert_array_equal(actual[field], reference[field])

    with torch.no_grad():
        prefix, queries = frozen_prefix(a, group, row['clip'], window[:-1])
        ids = torch.tensor([i for i, _ in window[:-1]], device='cuda')
        target_id = window[-1][0]
        pred, partner = predict_relation(net, aux, prefix, ids, target_id)
        actual_frame = window[-1]
        alt_frame = window[-2]
        # Replace the held-out observation by another actual RGB/geometry
        # cache packet, keeping the prediction time and prefix fixed.
        teacher_a = held_observation(a, group, row['clip'], actual_frame, queries)
        teacher_b = held_observation(a, group, row['clip'], alt_frame, queries)
        target_a, valid_a = target_change(prefix, teacher_a, ids, target_id, partner)
        target_b, valid_b = target_change(prefix, teacher_b, ids, target_id, partner)
        alternate, _ = predict_relation(net, aux, prefix, ids, target_id)
        torch.testing.assert_close(pred, alternate, rtol=0, atol=0)
        valid = valid_a & valid_b
        assert valid.any()
        target_response = float((target_a[valid] - target_b[valid]).abs().max())
        changed, _ = frozen_prefix(a, group, row['clip'], list(reversed(window[:-1])))
        changed_pred, _ = predict_relation(net, aux, changed, ids, target_id)
        prefix_response = float((pred - changed_pred).abs().max())
        assert target_response > 0 and prefix_response > 0

    net.train()
    rel, diag = relation_terms(a, group, net, aux, row['clip'], window)
    probes = (net.phi[0].weight, net.layers[0].qkv.weight, net.layers[-1].qkv.weight, aux.projection.weight)
    grads = [float(g.float().norm()) for g in torch.autograd.grad(rel, probes)]
    assert all(np.isfinite(g) and g > 0 for g in grads)
    assert diag['valid_pairs'] > 0 and max(diag['target_variance']) > 0
    rel_value = float(rel.detach())
    del rel
    initial = deepcopy((net.state_dict(), head.state_dict(), aux.state_dict()))
    reports = []
    for arm, weight in zip(ARMS, LAMBDA):
        for model, state in zip((net, head, aux), initial):
            model.load_state_dict(state)
            model.train()
        opt = torch.optim.AdamW([*net.parameters(), *head.parameters(), *aux.parameters()],
                                lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        reports.append(dict(arm=arm, **update(a, group, net, head, aux, opt, loss, p,
                                             row, obs, window, weight, cfg['clip'])))
        del opt
        torch.cuda.empty_cache()
    core.save(OUT / 'smoke.json', dict(config=core.digest(OUT/'config.json'), device=torch.cuda.get_device_name(),
              clip=row['id'], edited_context=len(row['frames']), real_window=window, generated=generated,
              prep_seconds=prep_seconds, cache_seconds=cache_seconds, loc_max_diff=0., held_out_max_diff=0.,
              target_response=target_response, prefix_response=prefix_response, auxiliary_gradients=grads,
              auxiliary_loss=rel_value, diagnostics=diag, updates=reports,
              parameters={k: sum(v.numel() for v in m.parameters()) for k,m in
                          dict(frozen_a=a, frozen_group=group, relation=net, pixel=head, aux=aux).items()}))


def atomic_packet(path, q):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **q)
    tmp.replace(path)


def train(a, group, pixel, p, raw, cfg, loss, arm, weight, resume):
    dest = OUT / arm
    if dest.exists() and not resume:
        raise ValueError('Existing arm requires --resume')
    dest.mkdir(exist_ok=True)
    if (dest/'status.json').exists():
        assert core.read(dest/'status.json')['status'] == 'COMPLETE'
        return
    torch.manual_seed(SEED)
    net, head, aux = pool.PoolOrder().cuda(), deepcopy(pixel), Quantiles().cuda()
    models = dict(net=net, head=head, aux=aux)
    opt = torch.optim.AdamW([v for m in models.values() for v in m.parameters()],
                            lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    start_epoch, records, history, elapsed = 0, [], {}, 0.
    checkpoints = sorted(dest.glob('epoch[0-9][0-9].pt'))
    if checkpoints:
        cp = torch.load(checkpoints[-1], map_location='cpu', weights_only=True)
        for name, model in models.items():
            model.load_state_dict(cp[name])
        opt.load_state_dict(cp['optimizer'])
        torch.set_rng_state(cp['rng'])
        torch.cuda.set_rng_state(cp['cuda_rng'])
        start_epoch, records, history, elapsed = (cp[k] for k in ('epoch','records','monitor','seconds'))
        del cp
    started = time.monotonic()
    held = set(raw['relation_monitor_sources'])
    for epoch, order in enumerate(p['orders'], 1):
        if epoch <= start_epoch:
            continue
        for model in models.values():
            model.train()
        for i in order:
            row = p['sets']['train'][i]
            windows = raw['windows'][row['clip']]
            window = windows[epoch-1] if row['source'] not in held and len(windows) >= epoch else None
            t = time.monotonic()
            obs = pool.observation(group, p, row)
            prep = time.monotonic() - t
            result = update(a, group, net, head, aux, opt, loss, p, row, obs, window, weight, cfg['clip'])
            del obs
            records.append(dict(epoch=epoch, video=row['id'], input_seconds=prep, **result))
            print(f'{arm} epoch={epoch}/3 update={len(records)}/{cfg["updates"]} lr={cfg["lr"]} '
                  f'video={row["id"]} {records[-1]}', flush=True)
        for model in models.values():
            model.eval()
        report = []
        with torch.no_grad():
            for row in p['sets']['train']:
                windows = raw['windows'][row['clip']]
                if row['source'] in held and len(windows) == 3:
                    value, diagnostics = relation_terms(a, group, net, aux, row['clip'], windows[0])
                    report.append(dict(source=row['source'], clip=row['clip'], loss=float(value), **diagnostics))
        history[str(epoch)] = report
        print('RELATION_MONITOR', arm, epoch, report, flush=True)
        core.atomic_torch(dest/f'epoch{epoch:02}.pt', dict(epoch=epoch, records=records, monitor=history,
             rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), seconds=elapsed+time.monotonic()-started,
             optimizer=opt.state_dict(), **{k: m.state_dict() for k,m in models.items()}))
    core.save(dest/'updates.json', records)
    core.save(dest/'relation_monitor.json', history)
    assert len(records) == cfg['updates'] and sum(r['supervised'] for r in records) == cfg['supervised']
    for model in models.values():
        model.eval()
    for split in ('calibration', 'evaluation'):
        for i, row in enumerate(p['sets'][split]):
            path = dest / f'{split}_{i:03}.npz'
            if not path.exists():
                atomic_packet(path, score_video(a, group, net, head, p, row))
                print('EVAL', arm, split, row['id'], len(row['targets']), flush=True)
    core.save(dest/'status.json', dict(status='COMPLETE', updates=len(records),
              supervised=sum(r['supervised'] for r in records), real_frames=sum(r['real_frames'] for r in records),
              seconds=elapsed + time.monotonic() - started, allocated=max(r['allocated'] for r in records),
              reserved=max(r['reserved'] for r in records)))


def summarize(p):
    score = xy.metrics
    rows, curves, macro, cutoffs = {}, {}, {}, {}
    names = [r['source'] for r in p['sets']['evaluation']]
    assert len(set(names)) == len(names)
    for arm in ARMS:
        def packets(split):
            for i, row in enumerate(p['sets'][split]):
                name = f'{split}_{i:03}.npz'
                with np.load(OUT/arm/name) as q, np.load(pool.PRE/'FULL_ADD'/name) as baseline:
                    assert q['frame'].tolist() == sorted(map(int, row['targets']))
                    assert all(np.array_equal(q[k], baseline[k]) for k in ('frame','gt'))
                    yield row, {k: q[k] for k in ('z','gt','frame')}
        cut = score.calibrate(packets('calibration'))
        cutoffs[arm] = dict(threshold=cut['threshold'], calibration_FPR=cut['FPR'])
        for row, q in packets('evaluation'):
            key = arm, row['source']
            curve = score.ranking(q['z'], q['gt'])
            curves[key] = curve
            rows[key] = dict(**pool.metrics(q, cut['threshold']), cap_FPR=curve[0,-1], cap_recall=curve[1,-1])
        macro[arm] = np.mean([curves[arm, source] for source in names], axis=0)
    cap = min(v[0,-1] for v in macro.values())
    sources, summary = [], []
    for arm in ARMS:
        i = np.searchsorted(macro[arm][0], cap + 1e-12, side='right') - 1
        for source in names:
            fpr, recall = curves[arm, source][:,i]
            rows[arm,source].update(matched_FPR=fpr, matched_recall=recall)
            sources.append(dict(arm=arm, source=source, **rows[arm,source]))
        entry = {key: float(np.mean([rows[arm, s][key] for s in names])) for key in rows[arm,names[0]]}
        summary.append(dict(arm=arm, **entry, **cutoffs[arm]))
    fields = tuple(rows[ARMS[0], names[0]])
    deltas = [dict(source=s, **{k: rows[ARMS[1],s][k]-rows[ARMS[0],s][k] for k in fields}) for s in names]
    for fn, data in [('macro', summary), ('sources', sources), ('source_deltas', deltas)]:
        score.write_csv(OUT/f'{fn}.csv', data)
    lines = ['# DiffuEraser 正常区域关系辅助对照', '',
             '**本轮核心修改**　在同一定位网络中增加真实训练片段的区域对辅助目标。',
             '**实际链路**　全片定位保持原样。辅助预测仅编码真实片段前缀，留出帧只产生监督。',
             '**实际执行情况**　两组末轮同帧结果如下。关系任务见各条件 relation_monitor.json。', '',
             'AP、前景 IoU 和 Dice 对正 GT 帧按来源平均。固定阈值来自 460 帧，独立评价 472 帧。',
             '近似匹配 FPR 是逐视频扫描后的排序诊断。真片 FPR 未评价。', '',
             '| 条件 | Pixel AP | 固定 Dice | 固定 IoU | 固定 FPR | 固定召回 | 匹配 FPR | 匹配召回 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['arm']} | {r['AP']:.5f} | " + ' | '.join(f'{r[k]:.4%}' for k in
            ('Dice','IoU','FPR','recall','matched_FPR','matched_recall')) + ' |')
    for key in ('AP', 'matched_recall', 'IoU'):
        contribution = max(deltas, key=lambda d: abs(d[key]))
        remain = np.mean([d[key] for d in deltas if d is not contribution])
        lines += ['', f"{key} 平均差 {np.mean([d[key] for d in deltas]):+.6f}，"
                       f"升 {sum(d[key]>1e-9 for d in deltas)}/{len(deltas)}。"
                       f"最大绝对变化来源 {contribution['source']} ({contribution[key]:+.6f})，"
                       f"去除后平均差 {remain:+.6f}。"]
    (OUT/'result_card.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ('plan-only', 'smoke', 'resume', 'report-only'):
        mode.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    lock = core.exclusive_lock(OUT)
    torch.set_num_threads(4)
    p, cfg, raw = plan()
    if args.plan_only:
        return
    if args.report_only:
        summarize(p)
        return
    if not args.smoke:
        record = OUT/'smoke.json'
        if not record.is_file() or core.read(record)['config'] != core.digest(OUT/'config.json'):
            raise RuntimeError('Formal run requires a successful real GPU smoke on the frozen configuration')
        if not args.resume and any((OUT/arm).exists() for arm in ARMS):
            raise RuntimeError('Existing experiment requires --resume')
    assert torch.ones(1, device='cuda').sum().item() == 1
    torch.cuda.synchronize()
    a, group, pixel = pool.build()
    # Write experiment-local edited pre-temporal caches, leaving the old run intact.
    pool.OUT = OUT
    loss = xy.module('normal_pixel_loss', xy.HEAD/'head.py').pixel_terms
    if args.smoke:
        smoke(a, group, pixel, p, cfg, raw, loss)
        return
    prepare(p, raw)
    for arm, weight in zip(ARMS, LAMBDA):
        train(a, group, pixel, p, raw, cfg, loss, arm, weight, args.resume)
    summarize(p)
    core.save(OUT/'status.json', dict(status='COMPLETE', exit_code=0))


if __name__ == '__main__':
    main()
