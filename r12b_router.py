"""Round 12' P1: search-judged router (docs/threat_bank_r12b_prereg.md §2/§5).

A small MLP on the 882-dim obs v2 (RouterMLP in hearts_net.py) trained on
the threat bank's gated states to predict
    y = 1  iff  v[B1 action] - v[champion action] > 1 SE of that gap
(records where B1's action equals the champion's, or either is illegal,
are dropped: no routing question exists there). Balanced BCE.
Holdout = the last 4 bank units (registered). Reported on holdout: AUC,
calibration (10 bins), and the EQUITY CAPTURED curve: for firing volumes
matched to v6.1's tier-2 volume and to 75/50/25% of tier-1 volume, the
mean over ALL holdout gated states of v[chosen] - v[champ] when routing
by the classifier vs by the router's confidence p_max at the same volume.

    python r12b_router.py --data "equity_data/threat_bank/bank_K256/u*.tbk" \
        --out equity_data/threat_bank/p1 --seed 1
"""
import argparse
import glob
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from hearts_net import RouterMLP
from threat_bank import load


def split(paths, holdout_units=4):
    paths = sorted(paths)
    return load(paths[:-holdout_units]), load(paths[-holdout_units:])


def labelled(r):
    c, b = r['act_champ'].astype(int), r['act_b1'].astype(int)
    idx = np.arange(len(r))
    ok = (c != b) & (r['mask'][idx, c] == 1) & (r['mask'][idx, b] == 1)
    gap = r['mean'][idx, b] - r['mean'][idx, c]
    se = np.hypot(r['se'][idx, b], r['se'][idx, c])
    y = (gap > se).astype(np.float32)
    return ok, y, gap


def auc(score, y):
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


def captured_curve(r, prob):
    """equity captured on ALL holdout gated states at matched volumes."""
    idx = np.arange(len(r)); c = r['act_champ'].astype(int); b = r['act_b1'].astype(int)
    vc = r['mean'][idx, c]; vb = r['mean'][idx, b]
    okb = (r['mask'][idx, b] == 1) & (r['mask'][idx, c] == 1)
    gain_b1 = np.where(okb, vb - vc, 0.0)                   # gain if B1 plays here
    pmax = r['pmax']
    out = {}
    tier2_vol = float((r['gate_hi'] == 1).mean())
    for name, vol in (('v61_tier2', tier2_vol), ('E75', 0.75), ('E50', 0.50), ('E25', 0.25)):
        k = max(1, int(round(vol * len(r))))
        by_p1 = np.argsort(-prob)[:k]; by_conf = np.argsort(-pmax)[:k]
        out[name] = {'volume': vol, 'theta_p1': float(prob[by_p1[-1]]),
                     'captured_by_p1': float(gain_b1[by_p1].sum() / len(r)),
                     'captured_by_confidence': float(gain_b1[by_conf].sum() / len(r))}
    out['oracle_ceiling_(fire iff gain>0)'] = float(gain_b1[gain_b1 > 0].sum() / len(r))
    out['always_b1'] = float(gain_b1.sum() / len(r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--holdout-units', type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train, hold = split(glob.glob(a.data), a.holdout_units)
    ok_t, y_t, _ = labelled(train); ok_h, y_h, gap_h = labelled(hold)
    Xt = torch.from_numpy(np.ascontiguousarray(train['obs'][ok_t])).float().to(device)
    Yt = torch.from_numpy(y_t[ok_t]).to(device)
    Xh = torch.from_numpy(np.ascontiguousarray(hold['obs'])).float().to(device)
    pos = float(Yt.mean())
    print(f'train labelled {len(Xt)} (pos rate {pos:.3f}) / holdout {len(hold)} gated, {int(ok_h.sum())} labelled')
    net = RouterMLP().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)
    w1 = torch.tensor((1 - pos) / max(pos, 1e-3), device=device)
    best = None
    res = {'seed': a.seed, 'train_labelled': int(len(Xt)), 'pos_rate': pos, 'epochs': {}}
    for ep in range(1, a.epochs + 1):
        net.train(); perm = torch.randperm(len(Xt), device=device); t0 = time.time(); tot = 0.0
        for s in range(0, len(Xt), 256):
            i = perm[s:s + 256]
            loss = F.binary_cross_entropy_with_logits(net(Xt[i]).squeeze(1), Yt[i], pos_weight=w1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item() * len(i)
        net.eval()
        with torch.no_grad():
            prob = torch.sigmoid(net(Xh).squeeze(1)).cpu().numpy()
        A = auc(prob[ok_h], y_h[ok_h])
        bins = np.clip((prob[ok_h] * 10).astype(int), 0, 9)
        calib = [[float(np.mean(prob[ok_h][bins == k])) if (bins == k).any() else None,
                  float(np.mean(y_h[ok_h][bins == k])) if (bins == k).any() else None,
                  int((bins == k).sum())] for k in range(10)]
        m = {'train_loss': tot / len(Xt), 'holdout_auc': A, 'calibration_bins': calib,
             'captured': captured_curve(hold, prob), 'seconds': round(time.time() - t0, 1)}
        res['epochs'][ep] = m
        print(f'epoch {ep}: loss {m["train_loss"]:.4f} | holdout AUC {A:.3f} | captured@E50 p1 '
              f'{m["captured"]["E50"]["captured_by_p1"]:+.5f} vs conf {m["captured"]["E50"]["captured_by_confidence"]:+.5f}')
        if best is None or A > best:
            best = A; torch.save(net.state_dict(), f'{a.out}.pth'); res['best_epoch'] = ep
        with open(f'{a.out}.json', 'w') as f:
            json.dump(res, f, indent=1)
    print(f'best holdout AUC {best:.3f} at epoch {res["best_epoch"]} -> {a.out}.pth')


if __name__ == '__main__':
    main()
