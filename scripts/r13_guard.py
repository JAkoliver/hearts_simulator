"""League r13 guard (docs/exploiter_league_r13_prereg.md §3.3).

Substrate verification (search 3a2abd36, equity efdfee07, hearts_web_model
untouched) and E50's three component state dicts tensor-equal to their source
files. Read-only, single process (no pools). Writes
equity_data/verdicts/r13_E50_guard.json; exit 0 = PASS.
"""
import hashlib
import json
import sys

import torch

EXPECT_MD5 = {
    'hearts_ai_search_match.pt': '3a2abd36',
    'hearts_equity.pt': 'efdfee07',
    'hearts_web_model.pth': '8a89da90',
    'Hall_of_Fame/hearts_model_milestone_1785322724.pth': '8a89da90',
    'equity_data/exploiter_r11/r11_E50_ensemble.pth': 'd6990fa1',
    'equity_data/exploiter_r11/r11_E50_ensemble_882.pt': '228c8f35',
    'equity_data/exploiter_r11/r11_E25_ensemble_882.pt': '85ee0851',
}
E50 = 'equity_data/exploiter_r11/r11_E50_ensemble.pth'
COMPONENTS = {   # key in the hybrid checkpoint -> frozen source file
    'champion_sd': 'Hall_of_Fame/hearts_model_milestone_1785322724.pth',   # 8a89da90
    'router_sd': 'v6_stage3/arma_lr1e-4.ep3.pth',                         # a9653255
    'specialist_sd': 'equity_data/exploiter_r9/B1/specialist_B1_end.pth',  # 50492c6d
}
GATE = 'moonhead2:0.1:0.17'
OUT = 'equity_data/verdicts/r13_E50_guard.json'


def md5_8(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:8]


def tensor_equal(a, b):
    if set(a) != set(b):
        return False, f'key mismatch: {len(set(a) ^ set(b))} keys differ'
    for k in a:
        if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]):
            return False, f'tensor differs: {k}'
    return True, f'{len(a)} tensors equal'


def main():
    out = {'md5': {}, 'components': {}, 'gate': None}
    ok = True
    for path, want in EXPECT_MD5.items():
        got = md5_8(path)
        out['md5'][path] = {'expect': want, 'got': got, 'pass': got == want}
        ok &= got == want
    ck = torch.load(E50, map_location='cpu', weights_only=True)
    out['gate'] = {'expect': GATE, 'got': ck.get('gate'), 'pass': ck.get('gate') == GATE}
    ok &= out['gate']['pass']
    for key, src in COMPONENTS.items():
        ref = torch.load(src, map_location='cpu', weights_only=True)
        eq, note = tensor_equal(ck[key], ref)
        out['components'][key] = {'source': src, 'source_md5': md5_8(src), 'pass': eq, 'note': note}
        ok &= eq
    out['guard_pass'] = bool(ok)
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print('GUARD PASS' if ok else 'GUARD FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
