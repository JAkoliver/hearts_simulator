"""Round 12' P2: search-distilled specialist (docs/threat_bank_r12b_prereg.md §2/§5).

Fine-tunes the r9 B1 specialist (v6 arm-a architecture, obs v2) on the
threat bank's gated states only, by imitation of the judge's per-action
values: soft target = softmax(mean / tau) over legal actions (tau fixed
at freeze from stage 0's K=256 per-action SE), loss = KL(target || net),
value / belief / moon / points heads FROZEN (only the trunk + policy head
train). Holdout = the last 4 bank units by file order (registered).

    python r12b_distill.py --data "equity_data/threat_bank/bank_K256/u*.tbk" \
        --out equity_data/threat_bank/p2_s1 --seed 1 [--lr 1e-5 --epochs 4]

Per epoch: <out>.epN.pth (raw V6 state dict, loadable as a hybrid
specialist) and <out>.json with holdout metrics: KL, argmax agreement
with the searcher, and EQUITY CAPTURED = mean over holdout gated states
of v[net argmax] - v[champion action], next to the same quantity for the
searcher's own argmax (the ceiling), for B1 (the current tier-2
specialist) and for arm a (the current tier-1).
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import headroom
from hearts_net import net_from_checkpoint
from threat_bank import load
from train import file_md5_8

B1 = 'equity_data/exploiter_r9/B1/specialist_B1_end.pth'   # 50492c6d
FROZEN = ('value_head', 'belief_head', 'moon_head', 'points_head', 'oracle')


def split(paths, holdout_units=4):
    paths = sorted(paths)
    assert len(paths) > holdout_units, 'too few bank units'
    return load(paths[:-holdout_units]), load(paths[-holdout_units:])


def targets(mean, mask, tau):
    m = torch.where(mask, mean, torch.full_like(mean, -1e9))
    return F.softmax(m / tau, dim=1)


def tensors(b, device):
    obs = torch.from_numpy(np.ascontiguousarray(b['obs'])).float().to(device)
    mask = torch.from_numpy(np.ascontiguousarray(b['mask'])).bool().to(device)
    mean = torch.from_numpy(np.nan_to_num(np.ascontiguousarray(b['mean']), nan=-1e9)).float().to(device)
    return obs, mask, mean


def confidence(b):
    """Per-record weight w = min(1, (v_best - v_second) / SE of that gap):
    the oracle's own confidence that it can rank the top two actions. States
    it cannot resolve (most of them at K=256: 76% have gap < 1 SE on the
    stage-0 sample) contribute proportionally less, instead of teaching the
    net a uniform policy (round 12's failure mode)."""
    m = np.nan_to_num(np.ascontiguousarray(b['mean']), nan=-1e9)
    se = np.nan_to_num(np.ascontiguousarray(b['se']), nan=0.0)
    order = np.argsort(-m, axis=1)
    i1, i2 = order[:, 0], order[:, 1]
    rows = np.arange(len(b))
    gap = m[rows, i1] - m[rows, i2]
    sd = np.hypot(se[rows, i1], se[rows, i2])
    w = np.where(sd > 0, np.minimum(1.0, gap / np.maximum(sd, 1e-9)), 1.0)
    return np.clip(w, 0.0, 1.0).astype(np.float32)


def captured(v, act, champ, mask):
    """mean over rows of v[act] - v[champ], rows where both legal (else 0)."""
    va = v.gather(1, act.unsqueeze(1)).squeeze(1)
    vc = v.gather(1, champ.unsqueeze(1)).squeeze(1)
    ok = mask.gather(1, act.unsqueeze(1)).squeeze(1) & mask.gather(1, champ.unsqueeze(1)).squeeze(1)
    return torch.where(ok, va - vc, torch.zeros_like(va))


@torch.no_grad()
def evaluate(net, hold, device, tau, batch=512):
    net.eval()
    kl_sum = agree = n = 0
    cap = {'net': 0.0, 'search': 0.0, 'b1': 0.0, 'arma': 0.0, 'ens': 0.0}
    ent = 0.0
    for s in range(0, len(hold), batch):
        b = hold[s:s + batch]
        obs, mask, mean = tensors(b, device)
        logits, _ = net(obs, mask)
        logp = F.log_softmax(logits, 1)
        tgt = targets(mean, mask, tau)
        kl = (tgt * (torch.log(tgt.clamp_min(1e-12)) - logp)).masked_fill(~mask, 0.0).sum(1)
        kl_sum += kl.sum().item(); n += len(b)
        pred = logits.argmax(1)
        srch = torch.from_numpy(b['act_search'].astype(np.int64)).to(device)
        champ = torch.from_numpy(b['act_champ'].astype(np.int64)).to(device)
        agree += (pred == srch).sum().item()
        p = logp.exp()
        ent += -(p * logp).masked_fill(~mask, 0.0).sum(1).sum().item()
        for k, a in (('net', pred), ('search', srch),
                     ('b1', torch.from_numpy(b['act_b1'].astype(np.int64)).to(device)),
                     ('arma', torch.from_numpy(b['act_arma'].astype(np.int64)).to(device)),
                     ('ens', torch.from_numpy(b['act_ens'].astype(np.int64)).to(device))):
            cap[k] += captured(mean, a, champ, mask).sum().item()
    net.train()
    return {'kl': kl_sum / n, 'search_argmax_agreement': agree / n, 'entropy': ent / n,
            'equity_captured': {k: v / n for k, v in cap.items()}, 'n': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default=B1)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--tau', type=float, required=True, help='fixed at freeze (stage-0 K=256 mean per-action SE)')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--holdout-units', type=int, default=4)
    a = ap.parse_args()
    headroom.apply_process_priority()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train, hold = split(glob.glob(a.data), a.holdout_units)
    print(f'bank: train {len(train)} / holdout {len(hold)} records; init {a.init} ({file_md5_8(a.init)})')
    net = net_from_checkpoint(a.init).to(device)
    for name, p in net.named_parameters():
        p.requires_grad = not any(name.startswith(f) for f in FROZEN)
    params = [p for p in net.parameters() if p.requires_grad]
    print(f'trainable {sum(p.numel() for p in params)} of '
          f'{sum(p.numel() for p in net.parameters())} params (heads frozen: '
          f'{sum(p.numel() for p in net.parameters()) - sum(p.numel() for p in params)}); tau {a.tau}')
    opt = torch.optim.Adam(params, lr=a.lr)
    res = {'init': a.init, 'init_md5': file_md5_8(a.init), 'lr': a.lr, 'tau': a.tau, 'seed': a.seed,
           'batch': a.batch, 'train_records': int(len(train)), 'holdout_records': int(len(hold)),
           'epoch0': evaluate(net, hold, device, a.tau), 'epochs': {}}
    print('epoch 0 (B1 as is):', json.dumps(res['epoch0']))
    net.train()
    n = len(train)
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); perm = np.random.permutation(n); tot = 0.0; wsum = 0.0; wn = 0
        for s in range(0, n, a.batch):
            headroom.pace()
            b = train[perm[s:s + a.batch]]
            obs, mask, mean = tensors(b, device)
            logits, _ = net(obs, mask)
            logp = F.log_softmax(logits, 1)
            tgt = targets(mean, mask, a.tau)
            w = torch.from_numpy(confidence(b)).to(device)
            kl = (tgt * (torch.log(tgt.clamp_min(1e-12)) - logp)).masked_fill(~mask, 0.0).sum(1)
            loss = (w * kl).sum() / w.sum().clamp_min(1e-6)
            wsum += float(w.sum()); wn += len(b)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        m = evaluate(net, hold, device, a.tau)
        m['train_kl'] = tot / n; m['seconds'] = round(time.time() - t0, 1)
        m['mean_confidence_weight'] = wsum / max(1, wn)
        res['epochs'][ep] = m
        torch.save(net.state_dict(), f'{a.out}.ep{ep}.pth')
        print(f'epoch {ep}: train KL {m["train_kl"]:.4f} | holdout KL {m["kl"]:.4f} agree '
              f'{m["search_argmax_agreement"]:.3f} entropy {m["entropy"]:.3f} | captured net '
              f'{m["equity_captured"]["net"]:+.5f} (search {m["equity_captured"]["search"]:+.5f}, '
              f'b1 {m["equity_captured"]["b1"]:+.5f}, arma {m["equity_captured"]["arma"]:+.5f}) | {m["seconds"]}s')
        with open(f'{a.out}.json', 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
