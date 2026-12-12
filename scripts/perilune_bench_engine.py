"""Perilune (raw network) as an engine for an external JSON-line Hearts bench.

Speaks the seat-line protocol of brunotourwe/hearts-bench-findings
(bench/PROTOCOL.md): one JSON object per line on stdin, one answer per line
on stdout, one process per seat per game. Every request carries the seat's
whole view, so the engine is stateless: it rebuilds a world consistent with
that view in Perilune's own engine (hearts_env.set_deal + a replay of the
pass and the tricks so far), observes for the seat, and plays the network's
argmax - the same decision path the live site uses (hearts_web/server.py
_TierNet.act: for a gated ensemble, the champion arm alone whenever no
opponent is moon-alive, else the full module).

The made-up cards of the other seats (the bench's `hiddenFill`, requested
with "wantsFill": true) only make the replay possible: Perilune's
observation is info-honest, so the answer does not depend on them (the
bench's stage 2 checks exactly that).

    python scripts/perilune_bench_engine.py --model <ckpt.pth> [--ctx zero|dir]

--ctx: the match-context 'deals played' input for a single bench deal (the
request's dealNumber, 0 there). 'zero' (default) passes it through; 'dir'
sets it to the deal index Perilune's own matches would have for that pass
direction (left 0, right 1, across 2, hold 3).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
SUITS = ['C', 'D', 'S', 'H']             # == Perilune's Suit enum order
DIR_INDEX = {'left': 0, 'right': 1, 'across': 2, 'hold': 3}   # HeartsEnv pass_direction
OFFSET = {'left': 1, 'right': 3, 'across': 2}


def card_id(code):
    return SUITS.index(code[-1]) * 13 + RANKS.index(code[:-1])


def card_code(i):
    return RANKS[i % 13] + SUITS[i // 13]


class Engine:
    def __init__(self, model_path, ctx_mode):
        # Anything a library prints during import/load must not reach the
        # protocol stream.
        real_stdout, sys.stdout = sys.stdout, sys.stderr
        try:
            import numpy as np
            import torch
            torch.set_num_threads(1)
            import hearts_env
            from hearts_match_env import match_ctx_row
            from hearts_net import net_from_checkpoint
            self.np, self.torch = np, torch
            self.hearts_env, self.match_ctx_row = hearts_env, match_ctx_row
            net = net_from_checkpoint(model_path, map_location='cpu')
            net.eval()
            self.net = net
            self.dim = 882 if getattr(net, 'OBS_DIM', 556) == 882 else 556
            self.fast = net.champion if (self.dim == 882 and hasattr(net, 'champion')) else None
        finally:
            sys.stdout = real_stdout
        self.ctx_mode = ctx_mode

    # ---- rebuilding the seat's world in Perilune's engine ---------------
    def _world(self, req):
        """Return (env, scores array, deals_played) positioned at req's decision."""
        np = self.np
        me = req['seat']
        direction = req['passDirection']
        fill = {int(k): v for k, v in (req.get('hiddenFill') or {}).items()}
        if len(fill) != 3:
            raise ValueError('needs hiddenFill for the three other seats ("wantsFill": true)')

        played = {s: [] for s in range(4)}
        for t in req['tricks']:
            for k, c in enumerate(t['cards']):
                played[(t['leader'] + k) % 4].append(c)
        cur = req['trick'] or {'leader': None, 'cards': []}
        for k, c in enumerate(cur['cards']):
            played[(cur['leader'] + k) % 4].append(c)

        passing = req['phase'] == 'pass'
        if passing:
            pre = {s: list(fill[s]) for s in fill}
            pre[me] = list(req['hand'])
            passed = None
        else:
            post = {s: list(fill[s]) + played[s] for s in fill}
            post[me] = list(req['hand']) + played[me]
            o = OFFSET.get(direction)
            if o is None:
                pre, passed = post, None
            else:
                passed = {me: list(req['passed']), (me - o) % 4: list(req['received'])}
                for s in range(4):
                    if s not in passed:
                        # Unknown to this seat: any three cards the receiver holds
                        # after the pass (the receiver gets them from s alone).
                        passed[s] = sorted(post[(s + o) % 4], key=card_id)[:3]
                pre = {}
                for s in range(4):
                    recv = passed[(s - o) % 4]
                    hand = [c for c in post[s] if c not in recv] + passed[s]
                    pre[s] = hand
        for s in range(4):
            if len(pre[s]) != 13:
                raise ValueError(f'rebuilt pre-pass hand of seat {s} has {len(pre[s])} cards')

        env = self.hearts_env.HeartsEnv(seed=1, enable_passing=True)
        want = DIR_INDEX[direction]
        for _ in range(8):
            env.reset()
            if env.get_pass_direction() == want:
                break
        else:
            raise RuntimeError('could not reach pass direction ' + direction)
        env.set_deal([[card_id(c) for c in pre[s]] for s in range(4)])

        if passing:
            for s in range(me):                  # seats before me pick first in Perilune
                for c in sorted(pre[s], key=card_id)[:3]:
                    env.step(card_id(c))
        else:
            if passed is not None:
                for s in range(4):
                    for c in passed[s]:
                        env.step(card_id(c))
            for t in req['tricks'] + ([cur] if cur['cards'] else []):
                for k, c in enumerate(t['cards']):
                    seat = (t['leader'] + k) % 4
                    if env.get_current_player() != seat:
                        raise RuntimeError(f'replay: engine expects seat {env.get_current_player()}, '
                                           f'bench says {seat} plays {c}')
                    env.step(card_id(c))
        if env.get_current_player() != me:
            raise RuntimeError(f'replay ended at seat {env.get_current_player()}, not {me}')

        scores = np.array(req.get('scores') or [0, 0, 0, 0], dtype=np.float64)
        deals = int(req.get('dealNumber') or 0) if self.ctx_mode == 'zero' else want
        return env, scores, deals

    def _act(self, env, scores, deals, me):
        np, torch = self.np, self.torch
        base = np.asarray(env.observe(), dtype=np.float32)
        ctx = self.match_ctx_row(scores, deals, me)
        obs = np.concatenate([base, ctx])
        if self.dim == 882:
            obs = np.concatenate([obs, np.asarray(env.observe_ext(), dtype=np.float32)])
        legal = [a for a in env.get_legal_actions() if a != -1]
        mask = torch.zeros(1, 52, dtype=torch.bool)
        mask[0, legal] = True
        x = torch.from_numpy(obs).unsqueeze(0)
        with torch.no_grad():
            module, dim = self.net, self.dim
            if self.fast is not None and not bool((x[0, 873:876] > 0.5).any()):
                module, dim = self.fast, 556
            out = module(x[:, :dim], mask)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        logits = logits.masked_fill(~mask, float('-inf'))
        return int(torch.argmax(logits, dim=1).item()), legal

    def decide(self, req):
        env, scores, deals = self._world(req)
        me = req['seat']
        if req['phase'] == 'pass':
            picks = []
            for _ in range(3):
                a, _legal = self._act(env, scores, deals, me)
                picks.append(card_code(a))
                env.step(a)
            o = OFFSET[req['passDirection']]
            return {'cards': picks, 'echo': {'passTo': (me + o) % 4}}
        a, legal = self._act(env, scores, deals, me)
        legal_codes = [card_code(i) for i in sorted(legal)]
        code = card_code(a)
        if code not in req['legal']:
            # Rules disagree with the referee: say so loudly, and let the
            # referee's own check stop the run.
            sys.stderr.write(f'perilune legal {legal_codes} vs bench {req["legal"]}\n')
        return {'card': code, 'echo': {'legal': legal_codes}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--name', default='perilune')
    ap.add_argument('--ctx', choices=['zero', 'dir'], default='zero')
    args = ap.parse_args()
    engine = Engine(args.model, args.ctx)     # load before the hello arrives
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get('type') == 'hello':
            ans = {'type': 'ready', 'name': args.name, 'version': os.path.basename(args.model)}
        else:
            ans = engine.decide(req)
        sys.stdout.write(json.dumps(ans) + '\n')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
