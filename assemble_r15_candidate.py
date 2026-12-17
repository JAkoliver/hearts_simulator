"""League r15 tier-1-band candidate assembly (docs/router_band_r15_prereg.md §2, §3).

    python assemble_r15_candidate.py --tag R0        # build R0 (+ trace)
    python assemble_r15_candidate.py --tag R50       # build R50 (+ trace)
    python assemble_r15_candidate.py --validate      # null contracts 1 and 3 on both

Both candidates are v6.2's three nets (champion 8a89da90 default; arm a
a9653255 router + tier 1; B1 50492c6d tier 2) with only the gate's lower
threshold changed: 'moonhead2:<T_lo>:0.17', T_lo 0.17 (R0) or 0.13 (R50).
Every build asserts trace == eager on real obs-v2 rows and that the trace
rejects 556.

--validate (prereg §3):
  1. on the first 4,096 v6-bank holdout rows: candidate == v6.2 BITWISE on
     every row outside (alive and 0.10 < p <= T_lo); candidate == the
     champion BITWISE on rows inside it; T_lo = 0.10 rebuilds v6.2 BITWISE
     everywhere; non-vacuous (argmax differs from v6.2's on some row);
  3. component state dicts tensor-equal to their source files.
Contract 2 (trace) runs in every build.
"""
import argparse
import ctypes
import os
import sys

import numpy as np
import torch

from hearts_net import net_from_checkpoint, save_hybrid
from train import file_md5_8

CHAMP = 'Hall_of_Fame/hearts_model_milestone_1785322724.pth'   # 8a89da90
ARMA = 'v6_stage3/arma_lr1e-4.ep3.pth'                         # a9653255
B1_SPEC = 'equity_data/exploiter_r9/B1/specialist_B1_end.pth'  # 50492c6d
V62 = 'equity_data/exploiter_r11/r11_E50_ensemble.pth'         # d6990fa1
OUT_DIR = 'equity_data/r15'
T_HI = 0.17
T_LO = {'R0': 0.17, 'R50': 0.13}
V62_T_LO = 0.1


def gate(t_lo):
    return f'moonhead2:{t_lo}:{T_HI}'


def build(path, t_lo):
    save_hybrid(path, CHAMP, B1_SPEC, gate=gate(t_lo), router_ckpt=ARMA)
    return net_from_checkpoint(path).eval()


def holdout(n=None):
    from v6_probe_eval import walk_holdout
    hold, _ = walk_holdout()
    if n:
        hold = hold[:n]
    obs = torch.from_numpy(np.concatenate(
        [np.ascontiguousarray(hold['obs']), np.ascontiguousarray(hold['ext'])],
        axis=1)).float() / 255.0
    mask = torch.from_numpy(np.ascontiguousarray(hold['mask'])).bool()
    return obs, mask


def run(fn, obs, mask, bs=256):
    lo, va = [], []
    with torch.no_grad():
        for i in range(0, len(obs), bs):
            l, v = fn(obs[i:i + bs], mask[i:i + bs])
            lo.append(l); va.append(v)
    return torch.cat(lo), torch.cat(va)


def same(a, b, rows):
    return bool(torch.equal(a[0][rows], b[0][rows]) and torch.equal(a[1][rows], b[1][rows]))


def tensor_equal(module, path):
    src = torch.load(path, weights_only=True, map_location='cpu')
    sd = module.state_dict()
    return set(sd) == set(src) and all(torch.equal(sd[k], src[k]) for k in sd), len(sd)


def validate():
    ok = True
    obs, mask = holdout(4096)
    v62 = net_from_checkpoint(V62).eval()
    assert v62.gate == 'moonhead2:0.1:0.17', v62.gate
    ref = run(v62, obs, mask)
    champ = run(lambda o, m: v62.champion(o[:, :556], m), obs, mask)
    with torch.no_grad():
        _, _, _, ml, _ = v62.router.forward_aux(obs, mask)
    alive = (obs[:, 872:876] > 0.5)[:, 1:].any(dim=1)
    p = torch.sigmoid(ml[:, 1:]).max(dim=1).values
    tmp = os.path.join(OUT_DIR, '_validate_tmp.pth')
    endpoint = build(tmp, V62_T_LO)
    c_end = same(run(endpoint, obs, mask), ref, torch.ones(len(obs), dtype=torch.bool))
    print(f'contract 1 rows {len(obs)}: gated (p > 0.1, alive) {int(((p > 0.1) & alive).sum())}; '
          f'T_lo 0.1 rebuilds v6.2 bitwise {c_end}')
    ok &= c_end
    for tag, t_lo in T_LO.items():
        cand = build(tmp, t_lo)
        out = run(cand, obs, mask)
        band = alive & (p > V62_T_LO) & (p <= t_lo)
        c_rest = same(out, ref, ~band)
        c_band = same(out, champ, band)
        diff = int((out[0].argmax(1) != ref[0].argmax(1)).sum())
        c_nv = diff > 0
        print(f'  {tag} ({cand.gate}): band rows {int(band.sum())}; == v6.2 outside the band '
              f'{c_rest}; == champion inside it {c_band}; argmax differs from v6.2 on {diff} rows '
              f'(non-vacuous {c_nv})')
        ok &= c_rest and c_band and c_nv
        for name, mod, path in (('champion', cand.champion, CHAMP), ('router', cand.router, ARMA),
                                ('specialist', cand.specialist, B1_SPEC)):
            eq, n = tensor_equal(mod, path)
            print(f'  {tag} contract 3 {name}: tensor-equal to {file_md5_8(path)} {eq} ({n} tensors)')
            ok &= eq
    os.remove(tmp)
    print('NULL CONTRACTS 1,3 ' + ('PASS' if ok else 'FAIL'))
    return ok


def assemble(tag):
    out_ckpt = os.path.join(OUT_DIR, f'r15_{tag}_ensemble.pth')
    out_trace = os.path.join(OUT_DIR, f'r15_{tag}_ensemble_882.pt')
    hy = build(out_ckpt, T_LO[tag])
    obs, mask = holdout(512)
    tr = torch.jit.trace(hy, (torch.zeros(1, 882), torch.ones(1, 52, dtype=torch.bool)))
    with torch.no_grad():
        a, b = tr(obs, mask), hy(obs, mask)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), 'trace != eager'
    try:
        tr(torch.zeros(1, 556), torch.ones(1, 52, dtype=torch.bool))
        print('FAIL: trace accepted 556')
        return False
    except Exception:
        pass
    tr.save(out_trace)
    print(f'candidate {tag}: gate {hy.gate}')
    print(f'  {out_ckpt}  ({file_md5_8(out_ckpt)})')
    print(f'  {out_trace} ({file_md5_8(out_trace)}) - contract 2: trace==eager on 512 rows, rejects 556')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', choices=sorted(T_LO))
    ap.add_argument('--validate', action='store_true')
    args = ap.parse_args()
    if os.name == 'nt' and not os.environ.get('HEARTS_NO_LOWPRI'):
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL
    os.makedirs(OUT_DIR, exist_ok=True)
    for path, want in ((CHAMP, '8a89da90'), (ARMA, 'a9653255'), (B1_SPEC, '50492c6d'),
                       (V62, 'd6990fa1')):
        got = file_md5_8(path)
        assert got == want, f'{path} md5 {got} != {want}'
    if args.validate:
        sys.exit(0 if validate() else 1)
    assert args.tag, '--tag required'
    sys.exit(0 if assemble(args.tag) else 1)
