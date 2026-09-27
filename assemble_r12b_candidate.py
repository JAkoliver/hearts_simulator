"""Round 12' cell assembly (docs/threat_bank_r12b_prereg.md §2/§5).

    python assemble_r12b_candidate.py --cell A --tag A50 --p1 <router.pth> --theta 0.41
    python assemble_r12b_candidate.py --cell B --tag B_s1e3 --p2 <specialist.pth>
    python assemble_r12b_candidate.py --cell C --tag C50 --p1 ... --theta ... --p2 ...
    python assemble_r12b_candidate.py --validate     # gate endpoint checks with a random RouterMLP

Cells (champion 8a89da90 default; arm a a9653255 = moon-head router):
  A  gate mlp2:0.1:theta, specialist B1 50492c6d, RouterMLP = P1
  B  gate moonhead2:0.1:0.26 (v6.1's router), specialist = P2
  C  gate mlp2:0.1:theta, specialist = P2, RouterMLP = P1
Every assembly asserts trace == eager on real obs-v2 rows and that the
trace rejects 556. --validate (freeze): with a RANDOM RouterMLP,
  (a) mlp2 theta=1.0 (never fires) == the raw champion's argmax on every row;
  (b) mlp2 theta=0.0 (fires on every tier-1 state) == the r10 B1 single-tier
      candidate d5222b1d (gate moonhead:0.1) bitwise;
  (c) gate_mask == forward's routing on every row;
  (d) v6.1 (710c2102) and the promoted r7 ensemble still load and trace
      bitwise-equal to their released traces (existing gates untouched).
"""
import argparse
import os
import sys

import numpy as np
import torch

from hearts_net import RouterMLP, net_from_checkpoint, save_hybrid
from train import file_md5_8

CHAMP = 'Hall_of_Fame/hearts_model_milestone_1785322724.pth'   # 8a89da90
ARMA = 'v6_stage3/arma_lr1e-4.ep3.pth'                         # a9653255
B1_SPEC = 'equity_data/exploiter_r9/B1/specialist_B1_end.pth'  # 50492c6d
B1_CAND = 'equity_data/exploiter_r9/B1/r9_B1_end_ensemble.pth'  # d5222b1d
V61 = 'equity_data/exploiter_r11/r11_E25_ensemble.pth'         # 710c2102
V61_TRACE = 'equity_data/exploiter_r11/r11_E25_ensemble_882.pt'  # 85ee0851
R7 = 'hybrid_champ_arma_moonhead_0p1.pth'                      # 8d7816d1
R7_TRACE = 'hybrid_champ_arma_moonhead_0p1_882_v2.pt'          # 4f6d396a
OUT_DIR = 'equity_data/threat_bank/cells'


def holdout_rows(n):
    from v6_probe_eval import walk_holdout
    hold, _ = walk_holdout()
    obs = torch.from_numpy(np.concatenate(
        [np.ascontiguousarray(hold['obs']), np.ascontiguousarray(hold['ext'])],
        axis=1)).float()[:n] / 255.0
    mask = torch.from_numpy(np.ascontiguousarray(hold['mask'])).bool()[:n]
    return obs, mask


def run(net, obs, mask, bs=256):
    lo, va = [], []
    with torch.no_grad():
        for i in range(0, len(obs), bs):
            l, v = net(obs[i:i + bs], mask[i:i + bs])
            lo.append(l); va.append(v)
    return torch.cat(lo), torch.cat(va)


def build(path, cell, spec, theta=None, p1=None):
    if cell == 'A':
        save_hybrid(path, CHAMP, B1_SPEC, gate=f'moonhead2:0.1:{theta}'.replace('moonhead2', 'mlp2'),
                    router_ckpt=ARMA, router2_ckpt=p1)
    elif cell == 'B':
        save_hybrid(path, CHAMP, spec, gate='moonhead2:0.1:0.26', router_ckpt=ARMA)
    elif cell == 'C':
        save_hybrid(path, CHAMP, spec, gate=f'mlp2:0.1:{theta}', router_ckpt=ARMA, router2_ckpt=p1)
    else:
        raise SystemExit(cell)
    return net_from_checkpoint(path).eval()


def trace_and_check(hy, out_trace, obs, mask):
    tr = torch.jit.trace(hy, (torch.zeros(1, 882), torch.ones(1, 52, dtype=torch.bool)))
    with torch.no_grad():
        a, b = tr(obs, mask), hy(obs, mask)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), 'trace != eager'
    try:
        tr(torch.zeros(1, 556), torch.ones(1, 52, dtype=torch.bool))
        raise SystemExit('FAIL: trace accepted 556')
    except RuntimeError:
        pass
    tr.save(out_trace)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', choices=['A', 'B', 'C'])
    ap.add_argument('--tag')
    ap.add_argument('--p1'); ap.add_argument('--theta', type=float); ap.add_argument('--p2')
    ap.add_argument('--validate', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    for path, want in ((CHAMP, '8a89da90'), (ARMA, 'a9653255'), (B1_SPEC, '50492c6d'),
                       (B1_CAND, 'd5222b1d'), (V61, '710c2102'), (R7, '8d7816d1')):
        assert file_md5_8(path) == want, path

    if args.validate:
        obs, mask = holdout_rows(4096)
        torch.manual_seed(12)
        tmp_mlp = os.path.join(OUT_DIR, '_rand_router.pth')
        torch.save(RouterMLP().state_dict(), tmp_mlp)
        champ = net_from_checkpoint(CHAMP).eval()
        lc = run(champ, obs[:, :556], mask)[0]
        b1 = net_from_checkpoint(B1_CAND).eval()
        lb = run(b1, obs, mask)
        tmp = os.path.join(OUT_DIR, '_validate_tmp.pth')
        a1 = build(tmp, 'A', None, theta=1.0, p1=tmp_mlp)
        la = run(a1, obs, mask)[0]
        print(f'(a) theta=1.0 vs champion: argmax mismatches {int((la.argmax(1) != lc.argmax(1)).sum())}/{len(obs)}')
        ok = bool((la.argmax(1) == lc.argmax(1)).all())
        a0 = build(tmp, 'A', None, theta=0.0, p1=tmp_mlp)
        l0 = run(a0, obs, mask)
        bit = torch.equal(l0[0], lb[0]) and torch.equal(l0[1], lb[1])
        print(f'(b) theta=0.0 vs r10 B1 candidate: bitwise {bit}')
        ok &= bit
        am = build(tmp, 'A', None, theta=0.5, p1=tmp_mlp)
        with torch.no_grad():
            g = torch.cat([am.gate_mask(obs[i:i + 256], None) for i in range(0, len(obs), 256)])
        lm = run(am, obs, mask)[0]
        diff = lm.argmax(1) != lc.argmax(1)
        print(f'(c) theta=0.5: fires on {int(g.sum())} rows; rows differing from champion but not gated: '
              f'{int((diff & ~g).sum())} (must be 0); differs on {int(diff.sum())} rows')
        ok &= int((diff & ~g).sum()) == 0 and int(g.sum()) > 0
        for ck, trp in ((V61, V61_TRACE), (R7, R7_TRACE)):
            hy = net_from_checkpoint(ck).eval(); tr = torch.jit.load(trp).eval()
            e = run(hy, obs[:1024], mask[:1024]); t = run(tr, obs[:1024], mask[:1024])
            same = torch.equal(e[0], t[0]) and torch.equal(e[1], t[1])
            print(f'(d) {ck} == released trace: {same}')
            ok &= same
        trace_and_check(am, os.path.join(OUT_DIR, '_validate_tmp_882.pt'), obs[:512], mask[:512])
        print('(e) mlp2 trace == eager, rejects 556')
        for f in (tmp, tmp_mlp, os.path.join(OUT_DIR, '_validate_tmp_882.pt')):
            os.remove(f)
        print('FREEZE VALIDATIONS ' + ('PASS' if ok else 'FAIL'))
        sys.exit(0 if ok else 1)

    assert args.cell and args.tag
    out_ckpt = os.path.join(OUT_DIR, f'r12b_{args.tag}_ensemble.pth')
    out_trace = os.path.join(OUT_DIR, f'r12b_{args.tag}_ensemble_882.pt')
    hy = build(out_ckpt, args.cell, args.p2, theta=args.theta, p1=args.p1)
    obs, mask = holdout_rows(512)
    trace_and_check(hy, out_trace, obs, mask)
    print(f'cell {args.cell} {args.tag}: gate {hy.gate}; specialist '
          f'{args.p2 or B1_SPEC} ({file_md5_8(args.p2 or B1_SPEC)}); router2 {args.p1} '
          f'({file_md5_8(args.p1) if args.p1 else "-"})')
    print(f'  {out_ckpt}  ({file_md5_8(out_ckpt)})')
    print(f'  {out_trace} ({file_md5_8(out_trace)}) - trace==eager, rejects 556')
