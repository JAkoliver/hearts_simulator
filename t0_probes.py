"""T0 information audit, Part B: decodability probes on the frozen champion
(docs/information_audit_t0_prereg.md §4, §5; freeze record §10).

Frozen 8a89da90 (Hall_of_Fame/hearts_model_milestone_1785322724.pth),
forward only. Representation: the trunk output after final_norm; every
B-feature is deal-level, so the matching token is the GLOBAL token
(value side, 320-d). Input baseline: the raw 556-dim observation.

Data: the v6 bank (expert_data/v6_bank/gen_*_t*.bin), PLAY records only
(flags bit 0 clear). Split BY MATCH with the bank's own rule:
md5(f'{file}:{match_id}') % 20 == 0 is holdout (all of it is scored);
the train subsample is whole non-holdout matches in a seeded shuffle
(seed 20261213), cut at exactly 200,000 records.

Features (relative frame; opponents = relative seats 1..3):
  B1 points each opponent has taken this deal (3 values)        R^2
  B2 each opponent REVEALED void in each suit (12)            AUC
     (public: the v1 input carries it at obs 165-180 in ABSOLUTE
     seats; the target is the relative-frame version, as for B1/B3 -
     the postmortem's relative-frame attribution item. Relative seat k
     = absolute (seat + k) % 4, verified against the taken-by planes.)
     Side figure, never banded: void from the TRUE hands (labels).
  B3 moon-alive per opponent (3)                               AUC
  B4 Q-spade status: unseen / captured by rel seat 0..3 (5-way) accuracy
  B5 current trick: winning seat so far (3-way, states with a
     card on the table) and points on the table (all states)   acc / R^2
  B6 points left in the deal, tricks left (2 values)            R^2
Within one quantity, per-seat / per-suit outputs are averaged (round-5
convention: B1 over 3 opponents, B2 over 12 opponent-suits, B3 over 3
opponents). A feature made of two quantities (B5: winner + points on the
table; B6: points left + tricks left) takes the WEAKER quantity's band.

Probes: primary linear (closed-form ridge lam=1 for R^2; full-batch
L-BFGS logistic/softmax, 200 iters, L2 1e-4, for AUC/acc - round 5's
code), secondary one-hidden-layer MLP (width 256, Adam 1e-3, wd 1e-4,
batch 1024, 15 epochs, seed 0, standardized inputs), input baseline =
the linear probe on the raw 556.

Bands (holdout, primary): decoded AUC/acc >= 0.95 or R^2 >= 0.90;
absent AUC/acc <= 0.80 or R^2 <= 0.60; partial between.

Part C (§5) is applied mechanically from the Part A readout's hot bins
and the registered axis->feature links.

Usage:
  python t0_probes.py --pilot            # timing only, prints NO scores
  python t0_probes.py --json out.json    # the registered run
"""
import argparse
import ctypes
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

from cloud.shard_check import V3_REC
from hearts_net import net_from_checkpoint

BANK_GLOB = 'expert_data/v6_bank/gen_*_t*.bin'
HOLDOUT_MOD = 20
CHAMPION = 'Hall_of_Fame/hearts_model_milestone_1785322724.pth'
CHAMPION_MD5 = '8a89da90'
TRAIN_N = 200_000
MIN_HOLDOUT = 50_000
SPLIT_SEED = 20261213
PEN = np.zeros(52, dtype=np.float32); PEN[39:52] = 1.0; PEN[36] = 13.0
PARTA = 'equity_data/t0_audit/partA_readout.json'
# registered §5 links, axis -> feature
# (§5: Q-spades<->B4, discarding<->B2, moon-alive<->B3, points in trick /
#  position<->B5, tricks 9-13<->B6, points taken<->B1 via the points-in-
#  trick and match-stage axes). Unlisted axes (hearts broken, legal moves)
#  have no linked feature.
LINKS = {'Q-spades status': ['B4'],
         'following vs discarding': ['B2'],
         'opponent moon-alive (gate off)': ['B3'],
         'points in current trick': ['B5', 'B1'],
         'position in trick': ['B5'],
         'trick number': ['B6'],          # only the 9-13 value is linked
         'match stage (highest total)': ['B1']}


def lowpri():
    if os.name == 'nt' and not os.environ.get('HEARTS_NO_LOWPRI'):
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ---------------------------------------------------------------- data
def scan_bank():
    """Per (file, match): holdout flag and play-record count."""
    info = []
    for path in sorted(glob.glob(BANK_GLOB)):
        raw = open(path, 'rb').read()
        assert raw[:4] == b'HMR3', path
        r = np.frombuffer(raw[32:], dtype=V3_REC)
        base = os.path.basename(path)
        play = (r['flags'] & 1) == 0
        mids, counts = np.unique(r['match_id'][play], return_counts=True)
        for m, c in zip(mids, counts):
            h = int(hashlib.md5(f'{base}:{int(m)}'.encode()).hexdigest(), 16)
            info.append((base, int(m), int(c), h % HOLDOUT_MOD == 0))
    return info


def select(info, pilot):
    hold = [(b, m) for b, m, c, h in info if h]
    pool = [(b, m, c) for b, m, c, h in info if not h]
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(len(pool))
    train, n = [], 0
    for i in order:
        if n >= TRAIN_N: break
        b, m, c = pool[i]; train.append((b, m)); n += c
    if not pilot:
        return {'train': train, 'hold': hold}
    # pilot: train-pool matches only, never the holdout; 20k fit / 5k score
    rest, n2, ptr, pev = [], 0, [], []
    k = 0
    for i in order[len(train):]:
        b, m, c = pool[i]
        if k < 20_000: ptr.append((b, m)); k += c
        elif n2 < 5_000: pev.append((b, m)); n2 += c
        else: break
    return {'train': ptr, 'hold': pev}


def load_ordered(keys, cap=None):
    """Records of `keys` in KEY order (so a cap drops the tail match)."""
    by = {}
    for b, m in keys: by.setdefault(b, []).append(m)
    cache = {}
    for base in by:
        raw = open(os.path.join(os.path.dirname(BANK_GLOB), base), 'rb').read()
        r = np.frombuffer(raw[32:], dtype=V3_REC)
        play = r[(r['flags'] & 1) == 0]
        cache[base] = play
    parts, n = [], 0
    for b, m in keys:
        p = cache[b]; x = p[p['match_id'] == m]
        parts.append(x); n += len(x)
        if cap is not None and n >= cap: break
    out = np.concatenate(parts)
    if cap is not None: out = out[:cap]
    return out.copy()


# ------------------------------------------------------------ targets
def targets(r):
    n = len(r)
    o = r['obs'].astype(np.float32) / 255.0
    e = r['ext']
    taken = (e[:, 104:312].reshape(n, 4, 52) > 127).astype(np.float32)
    seat_pts = (taken * PEN[None, None, :]).sum(2)                # (n,4) rel seats
    lab = r['labels'].reshape(n, 3, 52) > 0                         # true opp hands, rel 1..3
    true_void = np.stack([~lab[:, k, s * 13:(s + 1) * 13].any(1)
                          for k in range(3) for s in range(4)], 1)  # (n,12)
    seat = r['seat'].astype(np.int64); vt = r['obs'][:, 165:181] > 127   # absolute seat*4+suit
    void = np.stack([vt[np.arange(n), ((seat + k) % 4) * 4 + s]
                     for k in range(1, 4) for s in range(4)], 1)    # (n,12) revealed, relative
    moon = e[:, 316:320] > 127
    qs = e[:, 321:326].argmax(1)
    table = o[:, 52:104] > 0.5
    ntab = table.sum(1)
    posc = np.rint(e[:, 0:52].astype(np.float32) / 255.0 * 4).astype(np.int64) - 1
    win = np.full(n, -1, np.int64); bad = 0
    for i in np.nonzero(ntab > 0)[0]:
        cards = np.nonzero(table[i])[0]; ps = posc[i, cards]
        if sorted(ps.tolist()) != list(range(len(cards))): bad += 1; continue
        led = cards[ps == 0][0] // 13
        fol = [c for c in cards if c // 13 == led]
        wc = max(fol, key=lambda c: c % 13)
        wpos = int(posc[i, wc])
        win[i] = ((wpos - int(ntab[i])) % 4) - 1                    # rel 1..3 -> 0..2
    tpts = (table * PEN[None, :]).sum(1)
    tricks_won = np.rint(e[:, 312:316].astype(np.float32) / 255.0 * 13).sum(1)
    pts_left = 26.0 - seat_pts.sum(1)
    tricks_left = 13.0 - tricks_won
    return {'B1': seat_pts[:, 1:4], 'B1_4seat': seat_pts / 26.0,
            'B2': void.astype(np.int64), 'B2_true': true_void.astype(np.int64), 'B3': moon[:, 1:4].astype(np.int64),
            'B3_4seat': moon.astype(np.int64), 'any_pts': seat_pts.sum(1) > 0,
            'B4': qs, 'B5_win': win, 'B5_pts': tpts[:, None],
            'B6': np.stack([pts_left, tricks_left], 1), 'raw': o,
            'bad_trick_rows': bad}


@torch.no_grad()
def global_tokens(r, device):
    net = net_from_checkpoint(CHAMPION).to(device).eval()
    out = []
    for s in range(0, len(r), 2048):
        o = torch.from_numpy(r['obs'][s:s + 2048].astype(np.float32) / 255.0).to(device)
        out.append(net._tokens(o)[:, 0, :].float().cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------- probes
def r2(y, yhat):
    ss = ((y - y.mean(0)) ** 2).sum(0)
    return [float(v) for v in 1 - ((y - yhat) ** 2).sum(0) / np.maximum(ss, 1e-9)]


def ridge_fit(X, Y, lam=1.0):
    Xb = np.concatenate([X, np.ones((len(X), 1), np.float32)], 1)
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, Xb.T @ Y)
    return lambda Z: np.concatenate([Z, np.ones((len(Z), 1), np.float32)], 1) @ W


def auc(y, s):
    order = np.argsort(s, kind='stable'); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1; n1 = pos.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float('nan')
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logistic_fit(X, y, device, classes=None, iters=200):
    Xt = torch.from_numpy(X).to(device); yt = torch.from_numpy(y).to(device)
    mu, sd = Xt.mean(0, keepdim=True), Xt.std(0, keepdim=True) + 1e-6
    Xn = (Xt - mu) / sd
    k = classes or 1
    W = torch.zeros(X.shape[1], k, device=device, requires_grad=True)
    b = torch.zeros(k, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=iters, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        z = Xn @ W + b
        if classes:
            loss = torch.nn.functional.cross_entropy(z, yt.long())
        else:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z.squeeze(1), yt.float())
        loss = loss + 1e-4 * (W ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    def predict(Z):
        with torch.no_grad():
            return (((torch.from_numpy(Z).to(device) - mu) / sd) @ W + b).cpu().numpy()
    return predict


def mlp_fit(X, Y, kind, device, k):
    """kind: 'reg' (MSE, Y float n x k), 'bin' (BCE, Y n x k), 'cls' (CE, Y n)."""
    g = torch.Generator(device='cpu').manual_seed(0)
    torch.manual_seed(0)
    Xt = torch.from_numpy(X).to(device)
    mu, sd = Xt.mean(0, keepdim=True), Xt.std(0, keepdim=True) + 1e-6
    Xn = (Xt - mu) / sd
    Yt = torch.from_numpy(Y).to(device)
    if kind == 'reg':
        ym, ys = Yt.float().mean(0, keepdim=True), Yt.float().std(0, keepdim=True) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, k)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(X)
    for _ in range(15):
        perm = torch.randperm(n, generator=g).to(device)
        for s in range(0, n, 1024):
            idx = perm[s:s + 1024]; z = net(Xn[idx])
            if kind == 'reg':
                loss = torch.nn.functional.mse_loss(z, (Yt[idx].float() - ym) / ys)
            elif kind == 'bin':
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Yt[idx].float())
            else:
                loss = torch.nn.functional.cross_entropy(z, Yt[idx].long())
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    def predict(Z):
        with torch.no_grad():
            z = net((torch.from_numpy(Z).to(device) - mu) / sd)
            if kind == 'reg': z = z * ys + ym
            return z.cpu().numpy()
    return predict


def band(metric, v):
    if v != v: return 'n/a'
    if metric == 'r2':
        return 'decoded' if v >= 0.90 else 'absent' if v <= 0.60 else 'partial'
    return 'decoded' if v >= 0.95 else 'absent' if v <= 0.80 else 'partial'


RANK = {'absent': 0, 'partial': 1, 'decoded': 2, 'n/a': -1}


def score(Xtr, Xte, ytr, yte, metric, device, method, k=None):
    """method: 'linear' or 'mlp'. Returns (mean, per-output list)."""
    if metric == 'r2':
        f = ridge_fit(Xtr, ytr) if method == 'linear' else mlp_fit(Xtr, ytr, 'reg', device, ytr.shape[1])
        per = r2(yte, f(Xte)); return float(np.mean(per)), per
    if metric == 'auc':
        per = []
        if method == 'linear':
            for j in range(ytr.shape[1]):
                p = logistic_fit(Xtr, ytr[:, j], device); per.append(auc(yte[:, j], p(Xte).squeeze(1)))
        else:
            f = mlp_fit(Xtr, ytr, 'bin', device, ytr.shape[1]); z = f(Xte)
            per = [auc(yte[:, j], z[:, j]) for j in range(ytr.shape[1])]
        return float(np.nanmean(per)), per
    # accuracy, k classes
    f = logistic_fit(Xtr, ytr, device, classes=k) if method == 'linear' else mlp_fit(Xtr, ytr, 'cls', device, k)
    acc = float((f(Xte).argmax(1) == yte).mean()); return acc, [acc]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--json')
    a = ap.parse_args()
    lowpri()
    t_all = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    md5 = hashlib.md5(open(CHAMPION, 'rb').read()).hexdigest()
    assert md5.startswith(CHAMPION_MD5), md5
    log(f'champion md5 {md5[:8]} device {device} pilot={a.pilot}')
    t = time.time(); info = scan_bank(); sel = select(info, a.pilot)
    tr = load_ordered(sel['train'], cap=None if a.pilot else TRAIN_N)
    te = load_ordered(sel['hold'])
    log(f'data: train {len(tr)} ({len(sel["train"])} matches) holdout {len(te)} '
        f'({len(sel["hold"])} matches) [{time.time() - t:.0f}s]')
    if not a.pilot:
        assert len(tr) == TRAIN_N and len(te) >= MIN_HOLDOUT, (len(tr), len(te))
        assert not (set(sel['train']) & set(sel['hold']))
    t = time.time(); Ttr, Tte = targets(tr), targets(te)
    log(f'targets [{time.time() - t:.0f}s] bad trick rows: train {Ttr["bad_trick_rows"]} holdout {Tte["bad_trick_rows"]}')
    t = time.time(); Gtr, Gte = global_tokens(tr, device), global_tokens(te, device)
    log(f'champion forward [{time.time() - t:.0f}s]')
    reps = {'champion_global': (Gtr, Gte), 'raw_556': (Ttr['raw'], Tte['raw'])}
    jobs = [  # (name, metric, ytr, yte, mask_tr, mask_te, k)
        ('B1', 'r2', Ttr['B1'], Tte['B1'], None, None, None),
        ('B2', 'auc', Ttr['B2'], Tte['B2'], None, None, None),
        ('B3', 'auc', Ttr['B3'], Tte['B3'], None, None, None),
        ('B4', 'acc', Ttr['B4'], Tte['B4'], None, None, 5),
        ('B5_win', 'acc', Ttr['B5_win'], Tte['B5_win'], Ttr['B5_win'] >= 0, Tte['B5_win'] >= 0, 3),
        ('B5_pts', 'r2', Ttr['B5_pts'], Tte['B5_pts'], None, None, None),
        ('B6', 'r2', Ttr['B6'], Tte['B6'], None, None, None),
        ('side_B2_true_hands', 'auc', Ttr['B2_true'], Tte['B2_true'], None, None, None),
        # round-5 replication forms (reported side by side, never banded)
        ('r5_B1_4seat', 'r2', Ttr['B1_4seat'], Tte['B1_4seat'], None, None, None),
        ('r5_B3_4seat', 'auc', Ttr['B3_4seat'], Tte['B3_4seat'], None, None, None),
        ('r5_B3_4seat_given_points', 'auc', Ttr['B3_4seat'], Tte['B3_4seat'], Ttr['any_pts'], Tte['any_pts'], None),
    ]
    res = {'n_train': len(tr), 'n_holdout': len(te), 'train_matches': len(sel['train']),
           'holdout_matches': len(sel['hold']), 'probes': {}, 'timing_s': {}}
    for name, metric, ytr, yte, mtr, mte, k in jobs:
        res['probes'][name] = {'metric': metric}
        cells = [('champion_global', 'linear'), ('champion_global', 'mlp'), ('raw_556', 'linear')]
        if name.startswith(('r5_', 'side_')): cells = [('champion_global', 'linear'), ('raw_556', 'linear')]
        for rep, method in cells:
            Xtr, Xte = reps[rep]
            ytr_, yte_, Xtr_, Xte_ = ytr, yte, Xtr, Xte
            if mtr is not None: ytr_, Xtr_ = ytr[mtr], Xtr[mtr]
            if mte is not None: yte_, Xte_ = yte[mte], Xte[mte]
            t = time.time()
            mean, per = score(Xtr_, Xte_, ytr_, yte_, metric, device, method, k)
            dt = time.time() - t; res['timing_s'][f'{name}/{rep}/{method}'] = round(dt, 1)
            if not a.pilot:
                res['probes'][name][f'{rep}/{method}'] = {'mean': mean, 'per': per, 'n_test': int(len(yte_))}
            log(f'{name} {rep}/{method} [{dt:.0f}s]' + ('' if a.pilot else f' {metric}={mean:.4f}'))
        if metric == 'acc' and not a.pilot:
            yy = yte if mte is None else yte[mte]
            res['probes'][name]['majority_baseline'] = float(np.bincount(yy).max() / len(yy))
    res['timing_s']['total'] = round(time.time() - t_all, 1)
    log(f'total [{res["timing_s"]["total"]:.0f}s]')
    if a.pilot:
        print('PILOT: timing only; no scores computed into output', flush=True)
        if a.json: json.dump({'pilot': True, 'timing_s': res['timing_s'], 'n_train': len(tr), 'n_holdout': len(te)}, open(a.json, 'w'), indent=1)
        return
    # ---- bands (primary = champion_global/linear) ----
    P = res['probes']
    def pb(name):
        return band(P[name]['metric'], P[name]['champion_global/linear']['mean'])
    bands = {f: pb(f) for f in ('B1', 'B2', 'B3', 'B4')}
    b5w, b5p = pb('B5_win'), pb('B5_pts')
    bands['B5'] = min((b5w, b5p), key=lambda x: RANK[x])
    res['bands'] = bands
    b6c = [band('r2', v) for v in P['B6']['champion_global/linear']['per']]
    bands['B6'] = min(b6c, key=lambda x: RANK[x])
    res['bands_detail'] = {'B5_win': b5w, 'B5_pts': b5p,
                           'B6_points_left': b6c[0], 'B6_tricks_left': b6c[1]}
    res['mlp_bands'] = {n: band(P[n]['metric'], P[n]['champion_global/mlp']['mean'])
                        for n in ('B1', 'B2', 'B3', 'B4', 'B5_win', 'B5_pts', 'B6')}
    # ---- Part C (§5), mechanical ----
    pa = json.load(open(PARTA))
    hot = pa['hot_bins']; linked = []
    for hb in hot:
        axis, value = hb.split(' = ', 1)
        fs = LINKS.get(axis, [])
        if axis == 'trick number' and value != '9-13': fs = []
        linked.append({'bin': hb, 'features': fs, 'bands': {f: bands[f] for f in fs}})
    if pa['O3_flat']:
        outcome = 'O3'
    elif any(not l['features'] for l in linked):
        outcome = 'UNRESOLVED (a hot bin has no linked feature: reported, not resolved)'
    elif any(b != 'decoded' for l in linked for b in l['bands'].values()):
        outcome = 'O1'
    else:
        outcome = 'O2'
    res['partC'] = {'partA_hot_bins': hot, 'linked': linked, 'O3_flat': pa['O3_flat'], 'outcome': outcome}
    print(json.dumps({'bands': bands, 'bands_detail': res['bands_detail'], 'mlp_bands': res['mlp_bands'],
                      'partC': res['partC']}, indent=1), flush=True)
    if a.json: json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
