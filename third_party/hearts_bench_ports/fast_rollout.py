"""The C++ rollout loop (cpp/bruno_rollout.cpp, a port of hearts-sim.js's
rollout and rules-bot's play rules; Bruno Tourwé, MIT, see README.md) behind
the same answer as search_bot's Python loop: the root seat's rollout points
summed over the worlds, per candidate.

Used when the compiled _bruno_rollout module is present and the environment
variable BRUNO_ROLLOUT_PY is not "1" (which forces the Python loop).
"""
import os

from .cards import ORDER

try:
    from . import _bruno_rollout as _ext
except ImportError:  # not built: the Python loop is used
    _ext = None

ENABLED = _ext is not None and os.environ.get("BRUNO_ROLLOUT_PY") != "1"


def _ids(codes):
    return [ORDER[c] for c in codes]


def _mask(codes):
    m = 0
    for c in codes:
        m |= 1 << ORDER[c]
    return m


def totals(view, worlds, candidates):
    """[sum over worlds of rollout(apply(start_state(view, w), c))[seat]] per c."""
    seat = view["seat"]
    passed = view.get("passed") if view["phase"] == "play" else None
    target = view.get("target")
    masks = [[0 if s == seat else _mask(w[s]) for s in range(4)] for w in worlds]
    return _ext.rollout_totals(
        seat,
        [(t["leader"], _ids(t["cards"]), t["winner"]) for t in view["tricks"]],
        view["trick"]["leader"], _ids(view["trick"]["cards"]),
        bool(view["heartsBroken"]), _ids(view["hand"]),
        list(view["scores"]), -1 if target is None else int(target),
        _ids(passed) if passed else [],
        -1 if view.get("passTarget") is None else int(view["passTarget"]),
        masks, _ids(candidates))
