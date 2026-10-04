"""Round 12' exposure census for the learned router (prereg §2: theta "fixed
by the exposure census exactly as in r11").

v6.1 (710c2102) self-play on the vec harness, all four seats, no shooter;
on every decision where tier 1 fires (router p > 0.10 and an opponent
moon-alive) record ONLY q = sigmoid(RouterMLP(obs)). theta for the arms
that hand 75 / 50 / 25 % of tier-1 volume to the specialist = the 25th /
50th / 75th percentile of q. OUTCOME-BLIND: no score, moon or placement
statistic is computed.

    python r12b_census.py --p1 equity_data/threat_bank/p1.pth --json equity_data/threat_bank/census.json
"""
import argparse
import json
import time

import numpy as np
import torch

import headroom
from hearts_match_env import MatchVecEnv
from hearts_net import RouterMLP, net_from_checkpoint

V61 = 'equity_data/exploiter_r11/r11_E25_ensemble.pth'   # 710c2102


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p1', required=True)
    ap.add_argument('--matches', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=771_000_000)
    ap.add_argument('--json', required=True)
    ap.add_argument('--bs', type=int, default=2048)
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = net_from_checkpoint(V61).eval().to(device)
    mlp = RouterMLP(); mlp.load_state_dict(torch.load(a.p1, weights_only=True, map_location='cpu'))
    mlp = mlp.eval().to(device)
    n = a.matches
    vec = MatchVecEnv(n, a.seed)
    alive = np.ones(n, dtype=bool)
    qs, total, t0, steps = [], 0, time.time(), 0
    while alive.any():
        headroom.pace()
        g = np.flatnonzero(alive)
        obs_np = vec.observe_v2_batch(g)
        mask_np = vec.legal_mask_batch(g)
        actions = np.zeros(len(g), dtype=np.int64)
        for i in range(0, len(g), a.bs):
            obs = torch.from_numpy(obs_np[i:i + a.bs]).to(device)
            mask = torch.from_numpy(mask_np[i:i + a.bs]).to(device)
            with torch.no_grad():
                logits, _ = net(obs, mask)
                fired = net.gate_mask(obs, None)          # tier 1
                q = torch.sigmoid(mlp(obs)).squeeze(1)
            actions[i:i + a.bs] = logits.argmax(1).cpu().numpy()
            qs.append(q[fired].float().cpu().numpy())
        total += len(g)
        _, match_dones, _, _ = vec.step_batch(g, actions)
        for j in np.flatnonzero(match_dones):
            alive[int(g[j])] = False
        steps += 1
        if steps % 500 == 0:
            print(f'  step {steps}: {int((~alive).sum())}/{n} matches done ({time.time() - t0:.0f}s)', flush=True)
    q = np.concatenate(qs)
    q25, q50, q75 = (float(np.percentile(q, x)) for x in (25, 50, 75))
    hist, edges = np.histogram(q, bins=np.linspace(0, 1, 21))
    out = {'matches': n, 'seed': a.seed, 'decisions': int(total), 'tier1': int(len(q)),
           'tier1_share': len(q) / total, 'quantiles': {'q25': q25, 'q50': q50, 'q75': q75},
           'arms': {'75': round(q25, 3), '50': round(q50, 3), '25': round(q75, 3)},
           'hist_edges': [round(float(e), 2) for e in edges], 'hist_counts': [int(c) for c in hist],
           'seconds': time.time() - t0}
    with open(a.json, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
