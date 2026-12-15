# Field split diagnostic — results (2026-12-14)

Prereg: docs/field_split_prereg.md, signed 2026-12-14 12:16 PST.
- Freeze record §12 was written at 12:55, before any gain was read. No
  amendment was used.
- Instrument:
  - search_eval.cpp f77131c3, SearchPlayer.hpp 1efba6f3;
  - binary SearchEval_564e536a;
  - field_split.py b5c192fa, scripts/field_split_run.py e5b59a5e;
  - judge_calib.py 33db064b (loaders and clustering).
- Null contracts: equity_data/field_split/nulls.json (md5 3d2e0098), all
  PASS.
- M rule: equity_data/field_split/m_select.json (md5 715967ac), M = 32
  (the cap).
- Readout: equity_data/field_split/readout.json (md5 6c4f830d), one run.
  N1–N4 and N6 were re-checked on all 48 units first, and all passed.

**Registered outcome: reading O, opponent-driven.**
- The gate P0 rejects: the total drop from F0 to F2 is real on 32
  worlds.
- Q1 (opponents) is positive. Q2 (seat) is inconclusive, at essentially
  zero.
- In the prereg's words: the judge's edge is an edge against
  champion-like opponents. Field diversity is the lever. This supports
  the mixed-field program: the evaluation field first, then league PPO
  for ordinary play.

## What was measured
T0 Part A's D states: 10,234 states, 384 match clusters.
- Each state is replayed on M = 32 worlds:
  - world 0 is the true deal;
  - worlds 1–31 are hands sampled from the judge's belief.
- Common random numbers: every card and field sees the same worlds.
- Every legal card is forced, and the deal is played out in four fields:

  | field | the deciding seat continues as | the other three seats |
  |---|---|---|
  | F0 | v6.1 diag, true match context | v6.1 diag, true context |
  | F3 | v6.2 trace, zero context | v6.1 diag, true context |
  | F4 | v6.1 diag, true match context | v3-m7 anchors |
  | F2 | v6.2 trace, zero context | v3-m7 anchors |

- G_W is the points the judge's cross-fitted argmax J saves against the
  champion's card c in field W, averaged over the worlds. Positive is
  better.
- The contrasts:
  - opponents Δ_O = ½[(F4 − F0) + (F2 − F3)];
  - seat Δ_S = ½[(F3 − F0) + (F2 − F4)];
  - total Δ_T = F2 − F0 = Δ_O + Δ_S;
  - interaction I = (F2 − F4) − (F3 − F0).
- SEs are clustered by match.

## Primary tests

| test | mean (pts per decision) | SE | z | p (one-sided) | read |
|---|---|---|---|---|---|
| **P0** gate: Δ_T < 0 | **−0.0557** | 0.0103 | −5.40 | 3.3e-8 | **rejects** |
| **Q1** opponents: Δ_O < 0 | **−0.0557** | 0.0099 | −5.62 | 9.6e-9 | **positive** (Holm rejects) |
| **Q2** seat: Δ_S < 0 | −0.00001 | 0.0027 | −0.00 | 0.50 | **inconclusive** |
| I (reported, not tested) | +0.0048 | 0.0048 | 0.99 | | |

- The opponent effect accounts for all of the total drop.
- The seat result is tight, not just inconclusive. The one-sided 95%
  bound rules out a seat effect larger than about 0.0045 points, a
  twelfth of the opponent effect.

## Secondary readouts (§7, no bands)
Points saved against the champion's card c, as mean (z).

**Judge argmax J**

| bin (n) | F0 | F3 | F4 | F2 |
|---|---|---|---|---|
| D (10,234) | +0.097 (9.06) | +0.094 (8.85) | +0.038 (3.13) | +0.041 (3.33) |
| LEAD (2,760) | +0.183 (6.06) | +0.188 (6.08) | +0.060 (1.88) | +0.066 (2.05) |
| QS-HAND (1,608) | +0.186 (4.54) | +0.188 (4.54) | +0.020 (0.45) | +0.059 (1.37) |
| REST (6,476) | +0.065 (6.12) | +0.057 (5.44) | +0.040 (3.58) | +0.035 (3.20) |

**Arm b argmax** (the r14 LB route; the registered r14 line is LEAD)

| bin | F0 | F3 | F4 | F2 |
|---|---|---|---|---|
| D | −0.014 (−1.32) | −0.017 (−1.64) | −0.009 (−0.90) | −0.010 (−0.99) |
| **LEAD** | **−0.035 (−1.21)** | **−0.030 (−1.03)** | **−0.039 (−1.41)** | **−0.037 (−1.34)** |
| QS-HAND | −0.088 (−2.44) | −0.096 (−2.60) | −0.108 (−2.95) | −0.106 (−2.95) |
| REST | −0.000 (−0.03) | −0.007 (−0.80) | +0.010 (1.19) | +0.009 (1.02) |

**Arm a argmax** (the r14 LA route)

| bin | F0 | F3 | F4 | F2 |
|---|---|---|---|---|
| D | −0.016 (−1.53) | −0.018 (−1.73) | −0.016 (−1.55) | −0.013 (−1.25) |
| LEAD | −0.054 (−1.75) | −0.051 (−1.67) | −0.054 (−1.79) | −0.050 (−1.67) |
| QS-HAND | −0.068 (−1.52) | −0.083 (−1.81) | −0.112 (−2.46) | −0.086 (−1.92) |
| REST | −0.000 (−0.05) | −0.005 (−0.52) | +0.002 (0.26) | +0.001 (0.06) |

**Contrasts for J by bin**, as mean (z)

| bin | Δ_O | Δ_S | I | Δ_T |
|---|---|---|---|---|
| D | −0.056 (−5.62) | −0.000 (−0.00) | +0.005 (0.99) | −0.056 (−5.40) |
| LEAD | −0.122 (−4.08) | +0.006 (1.03) | +0.000 (0.04) | −0.116 (−3.89) |
| QS-HAND | −0.147 (−3.52) | +0.020 (2.24) | +0.038 (2.24) | −0.127 (−3.07) |
| REST | −0.023 (−2.76) | −0.006 (−2.02) | +0.003 (0.52) | −0.030 (−3.25) |

- **Arms a and b:** every contrast has |z| < 1.6 in every bin, except
  arm a's I on QS-HAND (+0.042, z 2.65). Neither arm's gain depends on
  the field.

**World 0 only** (the true deal; ties back to the calibration check)

| quantity | mean | SE |
|---|---|---|
| G_F0 | +0.084 | 0.035 |
| G_F3 | +0.062 | 0.035 |
| G_F4 | +0.001 | 0.032 |
| G_F2 | +0.009 | 0.031 |
| Δ_T | −0.074 | 0.043 |
| Δ_O | −0.068 | 0.041 |
| Δ_S | −0.007 | 0.015 |
| I | +0.030 | 0.027 |

- G_F0 and G_F2 on world 0 equal the calibration check's F0 P (+0.084)
  and T3 (+0.009). That holds by construction (null N2). Its total drop
  was 0.075.
- Going from 1 world to 32 cut the SE of Δ_T from 0.043 to 0.010.

**Match equity** (true totals)

| quantity | mean | SE | z |
|---|---|---|---|
| G_F0 | 0.00316 | 0.00023 | |
| G_F3 | 0.00312 | 0.00023 | |
| G_F4 | 0.00230 | 0.00027 | |
| G_F2 | 0.00232 | 0.00026 | |
| Δ_O | −0.00083 | 0.00020 | −4.08 |
| Δ_S | −0.000008 | 0.000047 | −0.17 |
| I | +0.00005 | 0.00009 | 0.53 |

**Ranking slope** (points per equity unit; seed B instruments seed A)

| field | D | LEAD |
|---|---|---|
| F0 | 47.4 [44.3, 50.7] | 45.5 [41.7, 49.7] |
| F3 | 47.1 [44.0, 50.4] | 45.1 [41.4, 49.6] |
| F4 | 45.8 [42.9, 48.8] | 44.6 [41.0, 48.8] |
| F2 | 45.8 [42.9, 48.8] | 44.7 [41.2, 48.6] |

**What the 32 worlds bought** (per-state contrasts for J on D)

| contrast | mean within-state variance (b) | variance of state means | between-state part (a) |
|---|---|---|---|
| Δ_O | 14.01 | 1.062 | 0.624 |
| Δ_S | 2.00 | 0.073 | 0.0107 |
| Δ_T | 15.98 | 1.140 | 0.640 |

- Δ_O's between-state part matches the probe (0.616 on u000).
- Δ_S's is smaller than the probe's (0.0107 against 0.0205). So at M =
  32 its SE is still about 2.6× its floor, not the 1.95× projected at
  freeze.
- That matters little here: Δ_S's SE of 0.0027 is already about a
  twentieth of the opponent effect (0.056).

## What this shows (within §6)
- **The drop is real.** On the true deal alone, the calibration check
  saw a 0.075-point drop with SE about 0.04. On 32 worlds the drop is
  0.056, z −5.40.
- **The opponents cause it.**
  - The judge's argmax saves 0.094–0.097 points per decision when the
    other three seats are v6.1. Against v3-m7 anchors it saves
    0.038–0.041.
  - Which net continues at the deciding seat makes no difference:
    v6.1 with true context or v6.2 with zero context.
  - The same holds in match equity.
- **Routing (§6 reading O):**
  - Field diversity is the lever.
  - The mixed-field program comes next: the evaluation field first, then
    league PPO for ordinary play.
  - The neutral raw screen's lack of match context is not what hid the
    judge's edge. The S routing (give candidates match context in
    screens) is not supported.

## Interpretation beyond the registered readings (not registered)
- **The judge keeps part of its edge against anchors.**
  - Over 32 worlds, J still saves +0.041 points per decision in F2 (z
    3.33).
  - The calibration check's inconclusive T3 (+0.009 on world 0) was
    mostly the noise of a single world.
  - So the edge is diluted by the opponents, not erased: about 58% of it
    is lost.
- **The r14 arm b line was mostly single-world noise.**
  - On world 0, arm b's leads cost 0.162 points per lead decision in F2
    (z −2.25).
  - Over 32 worlds they cost 0.037 (z −1.34), about the same as in
    every other field.
  - Arm b's leads save no points anywhere, but nothing here makes the
    anchors especially bad for them.
  - The r14 screen's LB result is match data and stands on its own. This
    only changes how much the calibration check's per-decision number
    explained it.
- **Both arms lose on QS-HAND decisions in every field.**
  - Arm b costs 0.09–0.11 points (z −2.4 to −3.0), and arm a 0.07–0.11.
  - These are secondary bins with no bands. A route that sends
    QS-HAND decisions to either arm would need its own test.
- **The ranking-slope puzzle persists.**
  - Slopes are 45.8–47.4 points per equity unit in all four fields, with
    overlapping CIs. Yet the argmax gain falls by more than half against
    anchors.
  - The calibration check's hypothesis still fits: large gaps between
    cards (clear blunders) cost points in every field, while the fine
    distinctions at the top are field-specific.
  - Untested.
- **A possible mechanism.** The judge's rollouts play the other seats
  with its own champion-family search net, so the opponents it models
  are champion-like. Its fine preferences may exploit how such
  opponents respond. Untested; the mixed-rollout judge idea is the direct
  test.
- **Two bin-level cells reach |z| ≈ 2 against the main pattern.**
  - In QS-HAND, Δ_S is +0.020 (z 2.24, v6.2 at the seat does better),
    and I is +0.038 (z 2.24).
  - In REST, Δ_S is −0.006 (z −2.02).
  - These are 2 of 12 bin cells, with no multiplicity control. Not
    acted on.

## What it does not show
- Opponents other than v3-m7. Whether the edge shrinks against other
  styles, humans, or a mixed field is exactly what the mixed evaluation
  field would measure.
- Which part of the seat bundle (net or context) would matter, if
  either did. Neither does here, at this power.
- Anything beyond one set of states (T0's D, v6.1 diag self-play) and
  one judge configuration (K = 256, two seeds).

## Run record
- **Pace probe** (u000 at M = 32, low priority): 1,343 s. N5 repeat
  247 s.
- **Units u001–u047** at M = 32, low priority, 2-wide, 12:55:51–23:50:28
  (10 h 55 m). The quote was about 12 h (9–18 h).
- **One operational stop at 20:54.**
  - The driver's pre-launch GPU check saw 7.4 GB free against its 8 GB
    minimum. Most of the memory in use (12.6 GB) was held by unit u035
    itself in its last seconds.
  - The driver halted the chain. u035 exited cleanly, but its output had
    not been renamed from .tmp.
  - u035 was checked by hand:
    - its log ran to the end;
    - all three guards were clean;
    - the file size was exactly 246 whole records.
  - It was renamed, the step the driver would have done, and recorded in
    run.log.
  - The same driver (e5b59a5e, unchanged) resumed u036–u047 at 20:55.
  - The readout's N1–N4 and N6 re-check passed on u035 with the rest.
- **Guard, over all 48 units:**

  | net | rows | sent to CPU | rows verified | largest verified difference | argmax mismatches |
  |---|---|---|---|---|---|
  | diag | 97,890,861 | 263,268 | 48,000 | 9.2e-5 | 0 |
  | screen | 23,065,216 | 61,013 | 48,000 | 6.6e-5 | 0 |
  | anchor (width 238) | 74,579,072 | 325,285 | 48,000 | 3.4e-5 | 0 |

- 10,875 states were replayed (10,234 in D), with 175,512 eligible
  decisions.
- Sampled worlds passed the consistency checks on 2,400 of 2,400 tested
  states.
- Registered readout: 21 s.
- Timings are in docs/speed_ledger.md.

## Files
- equity_data/field_split/readout.json, nulls.json, m_select.json
  (tracked).
- Untracked and gitignored:
  - units/uNNN.fsp, 48 files, 384 MB;
  - the unit logs and probe_u000.log;
  - n5_u000_repeat.fsp, n5.log;
  - run.log, the driver outputs, readout.log.
