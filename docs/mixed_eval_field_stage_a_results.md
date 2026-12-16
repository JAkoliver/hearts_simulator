# Mixed evaluation field, Stage A — results (2026-12-16)

Prereg: docs/mixed_eval_field_prereg.md, signed 2026-12-15 00:57 PST.
- Freeze record §13 was written before any validation outcome was read
  and extended before each later step; Stage A's one pre-unblinding
  amendment was used for the order change (A3 and A4 before the pilot).
- Branch mixed-field-ports (local only until the ports are cleared for
  publication). Readout: scripts/mixed_field_a5_a6.py 32a8b88f, committed
  (ddaf28a) before it read D1 or D2;
  equity_data/mixed_field/a5/a5_a6.json md5 8ed0319e, one run.

**Registered outcome: the instrument works (A1–A5 D1 pass), but D2
contradicts the match gate, and match context has no detectable value on
this field (A6). As registered, the field is not used as a guard until
the user reviews it; Stage B waits for that review.**

## The field
Opponents, with base and noisy (tau 1.0 / eps 0.25) variants, seated by
a 12-table block schedule (4 homogeneous tables, 8 mixed):
- {rules-bot, search-bot, moon-attacker}: our ports of Bruno Tourwé's
  bots (hearts-bench-findings @ 67b285e; search-bot without its
  wall-clock deadline). Results here are our measurements, not his
  bench's.
- {v3-m7}, {v4-m10}: never trained against, but seen in gates.
- {early v5-M}: admitted by A4.

## Stage A checks
| check | result |
|---|---|
| A1 port fidelity | 0 disagreements against the originals (11,000 seeds; 2,000 search-bot positions); C++ rollouts exact against Python |
| A2 null contracts F1–F6 | all PASS (seed 1,950,000,000) |
| A3 exact A/A, v6.2 vs v6.2 | all 45 paired differences exactly 0 |
| A4 diversity, 5,000 states | no held-out member reaches 0.90 agreement with a trained-pool member (max 0.547); four families |
| variance pilot | P 79,716 deals (set by G2 on the H2 family), L and Z 2,196 matches |
| A5 D1, v3-m7 vs v6.2 | **PASS** |
| A5 D2, 8a89da90 vs v6.2 | **contradicts** |
| A6 v6.2's context value | **not detected**; G4 report-only |
| A7 cost | one guard use 4.67 h at full speed (16 processes), 5.11 h at 12 |

## A5 and A6
Differences are candidate − v6.2 at the test seat; lower is better for
points and placement. Each unit is one seed; SE = SD/√n.

| read | n | mean | z | 95% CI |
|---|---|---|---|---|
| D1 P points (v3-m7) | 79,716 deals | +0.869 | 33.1 | +0.818 to +0.921 |
| D1 L placement (v3-m7) | 2,196 matches | +0.332 | 15.0 | +0.288 to +0.375 |
| **D2 L placement (8a89da90)** | 2,196 matches | **−0.026** | **−2.29** | −0.048 to −0.004 |
| D2 P points (8a89da90), no band | 79,716 deals | +0.219 | 13.9 | +0.188 to +0.250 |
| A6 v6.2 gap place(Z) − place(L) | 2,196 matches | −0.015 | −0.97 | −0.046 to +0.016 |
| 8a89da90 gap place(Z) − place(L), info | 2,196 matches | −0.022 | −1.55 | −0.050 to +0.006 |

## What it means
- **The instrument discriminates.** An old anchor is separated from the
  champion by more than 30 SE on deals and 15 SE on matches.
- **D2: v6.2 beats its own default net on points against unseen styles,
  but places slightly worse in matches.** v6.2 is 8a89da90 plus a
  moon-threat router and specialists; on deals it is ahead by 0.22
  pts/deal, on match placement behind by 0.026. The placement effect is
  small (under G3's margin of 0.030) but registered as "contradicts".
- **The D2 gap is not a context effect.** Neither net's placement gets
  worse when its match context is zeroed, and the zeroed runs point the
  same way (8a89da90 − v6.2 in Z ≈ −0.033 placement, from the means
  above).
- **A6:** v6.2's measured value of match context on this field is at
  most about 0.016 placement (upper CI). G4 cannot have a margin from
  this field at this n; it is reported only.

## Next
- User review of the field before any guard use (prereg §6 A5 D2).
- An exploratory breakdown of D2's L gap (by table family and by moon
  events) on the existing D2 files, labelled exploratory, follows below
  once run.
