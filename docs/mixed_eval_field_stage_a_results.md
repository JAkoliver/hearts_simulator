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
  rules-bot, search-bot and moon-attacker
  ([hearts-bench-findings](https://github.com/brunotourwe/hearts-bench-findings)
  @ 67b285e; third_party/hearts_bench_ports/). The ports are not
  affiliated with or endorsed by him, any bugs are ours, and results
  here are our measurements, not his bench's. Our search-bot runs
  without its 900 ms deadline, so its figures are not directly
  comparable with his.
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

## Exploratory: where D2's gap comes from (not registered)
scripts/mixed_field_d2_breakdown.py (fbd18327) on the D2 files after the
registered readout; equity_data/mixed_field/a5/d2_breakdown.json
(8b1f77be). Descriptive z, no multiplicity correction. Differences are
8a89da90 − v6.2; lower is better.

**v6.2 stops more moons.** Opponents shoot on 3.67% of P deals against
v6.2 and 5.15% against 8a89da90 (paired gap z 25). Most of the
difference is our port of Bruno Tourwé's moon-attacker (search-bot's row
comes from our port without the 900 ms deadline, so it is not directly
comparable with his bench):

| shooter | moons vs 8a89da90 | moons vs v6.2 |
|---|---|---|
| moon-attacker | 2,784 | 1,818 (−35%) |
| search-bot | 374 | 307 |
| early v5-M | 276 | 225 |
| v3-m7 | 239 | 191 |
| rules-bot | 236 | 188 |
| v4-m10 | 200 | 197 |

**All of v6.2's points lead comes from moon deals, and it pays for it on
the rest.**
- Deals with a moon in either arm (4,844 of 79,716): v6.2 ahead by 5.61
  pts (z 25.7), +0.34 pts/deal over all deals.
- Deals with no moon in either arm (74,872): **8a89da90 ahead by 0.130
  pts/deal** (z −17.8), about −0.12 pts/deal over all deals.
- By table: the net points gain appears on mixed tables (+0.333, z 16),
  where opponent moons are most frequent (6.5% of deals against
  8a89da90); on every family's homogeneous tables it is near 0, the
  moon-deal gain and the no-moon cost roughly cancelling.

**In matches the ordinary-play cost wins.**
- Matches where both arms conceded the same number of opponent moons
  (1,850 of 2,196): 8a89da90 places better by 0.041 (z −4.1).
- Matches where the counts differ (346): v6.2 better by 0.054 (z 1.1,
  noisy).
- v6.2 ends matches with 1.56 fewer points (z 4.8) yet places worse: a
  conceded moon adds 26 to the two other non-shooters too, so blocking
  it gains placement only against the shooter.
- The zeroed-context runs (Z) show the same pattern.

**Reading (a hypothesis, not a registered result):** v6.2's router and
specialists buy real moon defense against unseen styles, at a cost in
ordinary play that shows on moon-free deals. In deal points the defense
wins; in match placement the cost wins. The match gate's anchors (v3-m7,
v4-m10) shoot on only 0.8–2.0% of deals here, which may be why the gate
did not show it. Had this field been a guard, G3 would have blocked v6.2
over its default net (gap +0.026, one-sided upper bound 0.044 > 0.030).
Caveat: splitting by moon outcome conditions on something the nets
influence; the no-moon group is deals where nobody shot under either net,
the right place to see false-alarm cost, but still a post-hoc cut.

## Next
- **Field accepted by the user 2026-12-16 18:10 PST** (prereg §15): Stage B's
  guard rules apply to the next ordinary-play candidate that has passed its
  own screen. G4 is report-only.
