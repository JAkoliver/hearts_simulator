"""Round 12' diagnostic trace of the v6.1 champion (docs/threat_bank_r12b_prereg.md §4).

Wraps the promoted two-tier HeartsHybrid (710c2102) so ONE forward returns,
besides the served (logits, value), an aux row the C++ bank mode reads:
    aux[0] gate_lo   tier-1 fires (router p > 0.10 and an opponent moon-alive)
    aux[1] gate_hi   tier-2 fires (p > 0.26 and alive)
    aux[2] champion argmax   aux[3] arm-a argmax   aux[4] B1 argmax
    aux[5] p_max     the router's max opponent moon probability
The served outputs are asserted BITWISE equal to the champion-of-record
trace on real obs-v2 rows, and the gate bits equal HeartsHybrid.gate_mask
(tier 1) and forward()'s tier-2 condition. Output:
equity_data/threat_bank/v61_diag_882.pt (+ its md5 printed).

    python make_r12b_diag_trace.py
"""
import os

import numpy as np
import torch
import torch.nn as nn

from hearts_net import net_from_checkpoint
from train import file_md5_8

CKPT = 'equity_data/exploiter_r11/r11_E25_ensemble.pth'        # 710c2102
TRACE = 'equity_data/exploiter_r11/r11_E25_ensemble_882.pt'    # 85ee0851
OUT = 'equity_data/threat_bank/v61_diag_882.pt'


class HeartsHybridDiag(nn.Module):
    def __init__(self, hy):
        super().__init__()
        self.hy = hy
        kind, _, arg = hy.gate.partition(':')
        assert kind == 'moonhead2', hy.gate
        self.t_lo, self.t_hi = (float(x) for x in arg.split(':'))

    def forward(self, observation, legal_actions_mask):
        hy = self.hy
        lc, vc = hy.champion(observation[:, :556], legal_actions_mask)
        lr, vr, _, moon_logits, _ = hy.router.forward_aux(observation, legal_actions_mask)
        alive = (observation[:, 872:876] > 0.5)[:, 1:].any(dim=1)
        pmax = torch.sigmoid(moon_logits[:, 1:]).max(dim=1).values
        g_lo = (pmax > self.t_lo) & alive
        g_hi = (pmax > self.t_hi) & alive
        ls, vs = hy.specialist(observation, legal_actions_mask)
        gl = g_lo.unsqueeze(1)
        gh = g_hi.unsqueeze(1)
        logits = torch.where(gh, ls, torch.where(gl, lr, lc))
        value = torch.where(gh, vs, torch.where(gl, vr, vc))
        aux = torch.stack([g_lo.float(), g_hi.float(),
                           lc.argmax(1).float(), lr.argmax(1).float(), ls.argmax(1).float(),
                           pmax], dim=1)
        return logits, value, aux


def main():
    assert file_md5_8(CKPT) == '710c2102' and file_md5_8(TRACE) == '85ee0851'
    hy = net_from_checkpoint(CKPT).eval()
    diag = HeartsHybridDiag(hy).eval()
    served = torch.jit.load(TRACE).eval()
    from v6_probe_eval import walk_holdout
    hold, _ = walk_holdout()
    obs = torch.from_numpy(np.concatenate(
        [np.ascontiguousarray(hold['obs']), np.ascontiguousarray(hold['ext'])],
        axis=1)).float()[:4096] / 255.0
    mask = torch.from_numpy(np.ascontiguousarray(hold['mask'])).bool()[:4096]
    with torch.no_grad():
        l_ref, v_ref, g_ref = [], [], []
        l_d, v_d, a_d = [], [], []
        for i in range(0, len(obs), 256):
            o, m = obs[i:i + 256], mask[i:i + 256]
            l1, v1 = served(o, m); l_ref.append(l1); v_ref.append(v1)
            g_ref.append(hy.gate_mask(o, None))
            l2, v2, a2 = diag(o, m); l_d.append(l2); v_d.append(v2); a_d.append(a2)
        l_ref, v_ref, g_ref = torch.cat(l_ref), torch.cat(v_ref), torch.cat(g_ref)
        l_d, v_d, a_d = torch.cat(l_d), torch.cat(v_d), torch.cat(a_d)
    assert torch.equal(l_d, l_ref) and torch.equal(v_d, v_ref), 'diag served outputs != champion trace'
    assert torch.equal(a_d[:, 0].bool(), g_ref), 'gate_lo != gate_mask'
    assert bool((a_d[:, 1] <= a_d[:, 0]).all()), 'tier 2 not a subset of tier 1'
    print(f'served outputs bitwise == 85ee0851 on {len(obs)} rows; gate_lo == gate_mask; '
          f'tier-1 rate {a_d[:, 0].mean():.4f}, tier-2 rate {a_d[:, 1].mean():.4f}')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tr = torch.jit.trace(diag, (torch.zeros(1, 882), torch.ones(1, 52, dtype=torch.bool)))
    with torch.no_grad():
        for i in range(0, 1024, 256):
            o, m = obs[i:i + 256], mask[i:i + 256]
            t = tr(o, m); e = diag(o, m)
            assert torch.equal(t[0], e[0]) and torch.equal(t[1], e[1]) and torch.equal(t[2], e[2])
    try:
        tr(torch.zeros(1, 556), torch.ones(1, 52, dtype=torch.bool))
        raise SystemExit('FAIL: trace accepted 556')
    except RuntimeError:
        pass
    tr.save(OUT)
    print(f'{OUT} ({file_md5_8(OUT)}) - trace==eager, rejects 556')


if __name__ == '__main__':
    main()
