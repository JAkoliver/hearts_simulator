"""League r14 lead-routing candidate assembly (docs/lead_routing_r14_prereg.md §2, §3).

    python assemble_r14_candidate.py --tag LA        # build LA (+ trace)
    python assemble_r14_candidate.py --tag LB        # build LB (+ trace)
    python assemble_r14_candidate.py --validate      # null contracts 1-4 on both

Both candidates are v6.2 (champion 8a89da90 default; arm a a9653255 router
+ tier 1; B1 50492c6d tier 2; T_lo 0.1, T_hi 0.17) plus lead routing:
gate 'moonhead2lead:0.1:0.17:<src>', src a (LA) or b (LB, lead net arm b
8b1d1551). Every build asserts trace == eager on real obs-v2 rows and that
the trace rejects 556.

--validate (prereg §3, contracts 1-4):
  1. on the first 4,096 v6-bank holdout rows: candidate == v6.2 BITWISE on
     every row that is gated, non-lead or passing; on non-gated lead rows
     candidate == the lead net BITWISE; with the lead rule disabled the
     candidate == v6.2 BITWISE everywhere; the check is non-vacuous (the
     candidate's argmax differs from v6.2's on some rows);
  2. the lead rule reproduces T0's LEAD membership on Part A's 10,234 D
     states (2,760, state by state) and fires on 0 holdout passing records;
  3. trace == eager on 512 rows, trace rejects 556 (in the build);
  4. component state dicts tensor-equal to their source files.
"""
import argparse
import ctypes
import glob
import os
import sys

import numpy as np
import torch

from hearts_net import HeartsHybrid, net_from_checkpoint, save_hybrid
from train import file_md5_8

CHAMP = 'Hall_of_Fame/hearts_model_milestone_1785322724.pth'   # 8a89da90
ARMA = 'v6_stage3/arma_lr1e-4.ep3.pth'                         # a9653255
ARMB = 'v6_stage3/armb_lr3e-4.ep4.pth'                         # 8b1d1551
B1_SPEC = 'equity_data/exploiter_r9/B1/specialist_B1_end.pth'  # 50492c6d
V62 = 'equity_data/exploiter_r11/r11_E50_ensemble.pth'         # d6990fa1
OUT_DIR = 'equity_data/r14'
T_LO, T_HI = 0.1, 0.17
SRC = {'LA': 'a', 'LB': 'b'}


def gate(tag):
    return f'moonhead2lead:{T_LO}:{T_HI}:{SRC[tag]}'


def build(path, tag):
    save_hybrid(path, CHAMP, B1_SPEC, gate=gate(tag), router_ckpt=ARMA,
                lead_ckpt=ARMB if tag == 'LB' else None)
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
    passing = torch.from_numpy((hold['flags'] & 1) == 1)
    return obs, mask, passing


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
    obs, mask, passing = holdout(4096)
    v62 = net_from_checkpoint(V62).eval()
    assert v62.gate == 'moonhead2:0.1:0.17', v62.gate
    ref = run(v62, obs, mask)
    with torch.no_grad():
        _, _, _, ml, _ = v62.router.forward_aux(obs, mask)
    alive = (obs[:, 872:876] > 0.5)[:, 1:].any(dim=1)
    g_lo = (torch.sigmoid(ml[:, 1:]).max(dim=1).values > T_LO) & alive
    lead = HeartsHybrid.lead_rule(obs)
    routed = lead & ~g_lo
    print(f'contract 1 rows {len(obs)}: passing {int(passing.sum())}, gated {int(g_lo.sum())}, '
          f'lead {int(lead.sum())}, routed (non-gated lead) {int(routed.sum())}')
    tmp = os.path.join(OUT_DIR, '_validate_tmp.pth')
    for tag in ('LA', 'LB'):
        cand = build(tmp, tag)
        out = run(cand, obs, mask)
        leadnet = (lambda o, m: cand.router(o, m)) if tag == 'LA' else (lambda o, m: cand.lead(o, m))
        lref = run(leadnet, obs, mask)
        c_rest = same(out, ref, ~routed)
        c_lead = same(out, lref, routed)
        orig = HeartsHybrid.__dict__['lead_rule']
        HeartsHybrid.lead_rule = staticmethod(lambda o: torch.zeros(o.shape[0], dtype=torch.bool))
        try:
            off = run(cand, obs, mask)
        finally:
            HeartsHybrid.lead_rule = orig
        c_off = same(off, ref, torch.ones(len(obs), dtype=torch.bool))
        diff = int((out[0].argmax(1) != ref[0].argmax(1)).sum())
        c_nv = diff > 0
        print(f'  {tag} ({cand.gate}): == v6.2 off the routed rows {c_rest}; '
              f'== lead net on routed rows {c_lead}; lead rule disabled == v6.2 {c_off}; '
              f'argmax differs from v6.2 on {diff} rows (non-vacuous {c_nv})')
        ok &= c_rest and c_lead and c_off and c_nv
        # 4. components
        comps = [('champion', cand.champion, CHAMP), ('router', cand.router, ARMA),
                 ('specialist', cand.specialist, B1_SPEC)]
        if tag == 'LB':
            comps.append(('lead', cand.lead, ARMB))
        else:
            ok &= cand.lead is None
        for name, mod, path in comps:
            eq, n = tensor_equal(mod, path)
            print(f'  {tag} contract 4 {name}: tensor-equal to {file_md5_8(path)} {eq} ({n} tensors)')
            ok &= eq
    os.remove(tmp)

    # 2. lead rule vs T0 LEAD on Part A D states; never on passing records
    from t0_audit import load_pairs, features
    pairs = load_pairs(glob.glob('equity_data/t0_audit/partA/u*.tbk'))
    D = [a for _, a, _ in pairs if int(a['gate_lo']) == 0]
    o = torch.from_numpy(np.stack([a['obs'] for a in D])).float()
    rule = HeartsHybrid.lead_rule(o).numpy()
    t0 = np.array([features(a)['position in trick'] == 'lead' for a in D])
    obs_all, _, pas_all = holdout()
    fire_pass = int((HeartsHybrid.lead_rule(obs_all) & pas_all).sum())
    c2 = len(D) == 10234 and int(rule.sum()) == 2760 and bool((rule == t0).all()) and fire_pass == 0
    print(f'contract 2: D {len(D)}, rule fires {int(rule.sum())}, equals T0 LEAD state by state '
          f'{bool((rule == t0).all())}; holdout passing records {int(pas_all.sum())}, rule fires on '
          f'{fire_pass} -> {"PASS" if c2 else "FAIL"}')
    ok &= c2
    print('NULL CONTRACTS 1,2,4 ' + ('PASS' if ok else 'FAIL'))
    return ok


def assemble(tag):
    out_ckpt = os.path.join(OUT_DIR, f'r14_{tag}_ensemble.pth')
    out_trace = os.path.join(OUT_DIR, f'r14_{tag}_ensemble_882.pt')
    hy = build(out_ckpt, tag)
    obs, mask, _ = holdout(512)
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
    print(f'  {out_trace} ({file_md5_8(out_trace)}) - contract 3: trace==eager on 512 rows, rejects 556')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', choices=sorted(SRC))
    ap.add_argument('--validate', action='store_true')
    args = ap.parse_args()
    if os.name == 'nt' and not os.environ.get('HEARTS_NO_LOWPRI'):
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL
    os.makedirs(OUT_DIR, exist_ok=True)
    for path, want in ((CHAMP, '8a89da90'), (ARMA, 'a9653255'), (ARMB, '8b1d1551'),
                       (B1_SPEC, '50492c6d'), (V62, 'd6990fa1')):
        got = file_md5_8(path)
        assert got == want, f'{path} md5 {got} != {want}'
    if args.validate:
        sys.exit(0 if validate() else 1)
    assert args.tag, '--tag required'
    sys.exit(0 if assemble(args.tag) else 1)
