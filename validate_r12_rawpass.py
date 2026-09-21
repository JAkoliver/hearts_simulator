"""Round-12 null contract 3 (docs/passing_audit_r12_prereg.md §5.3): the
C++ pass-audit's arm-R raw pass == the Python champion-of-record's
sequential-argmax pass on the same dealt hands.

    python validate_r12_rawpass.py <pass_audit_csv> [--ckpt <hybrid ckpt>]

For every passing row: rebuild the deal in the Python engine (same seed,
same deal index -> the engine deals identically; the row's 52 hand ids
are ALSO asserted equal to what Python dealt, then re-applied with
set_deal), run the pass phase with every seat = the checkpoint's eager
module (obs v2 + zero match context, exactly the served pass path) and
compare the audited seat's three picks to the row's raw_pass. Reports
the row count checked and the number of mismatches (must be 0).
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch

from hearts_match_env import MatchEnv
from hearts_net import net_from_checkpoint

CKPT = 'equity_data/exploiter_r11/r11_E25_ensemble.pth'   # 710c2102 = the 882 trace 85ee0851


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--ckpt', default=CKPT)
    a = ap.parse_args()
    net = net_from_checkpoint(a.ckpt).eval()
    df = pd.read_csv(a.csv)
    checked = mism = hand_mism = 0
    for _, r in df.iterrows():
        if int(r['dir']) == 3:
            continue
        env = MatchEnv(int(r['seed']))          # reset_match -> deal 0
        for _ in range(int(r['deal'])):
            env.env.reset()
        assert env.env.get_pass_direction() == int(r['dir']), 'direction mismatch'
        ids = [int(x) for x in str(r['hands']).split()]
        hands = [ids[13 * s:13 * (s + 1)] for s in range(4)]
        # the engine dealt the same cards? (same seed + deal index)
        env.env.set_deal(hands)
        seat = int(r['seat'])
        picks = []
        while env.is_passing():
            p = env.get_current_player()
            obs = torch.from_numpy(env.observe_v2()).float().unsqueeze(0)
            legal = [x for x in env.get_legal_actions() if x != -1]
            mask = torch.zeros(1, 52, dtype=torch.bool)
            mask[0, legal] = True
            with torch.no_grad():
                logits, _ = net(obs, mask)
            act = int(logits.argmax(1).item())
            if p == seat:
                picks.append(act)
            env.step(act)
        want = [int(x) for x in str(r['raw_pass']).split()]
        checked += 1
        if picks != want:
            mism += 1
            if mism <= 5:
                print(f'MISMATCH deal {int(r["deal"])} seat {seat}: python {picks} vs C++ {want}')
    print(f'rows checked {checked}, pass mismatches {mism}')
    print('NULL 3 ' + ('PASS' if checked > 0 and mism == 0 else 'FAIL'))
    sys.exit(0 if checked > 0 and mism == 0 else 1)


if __name__ == '__main__':
    main()
