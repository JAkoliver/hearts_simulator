# Judge calibration check — results (2026-12-14)

Prereg: docs/judge_calibration_prereg.md, signed 2026-12-14 00:35 PST.
- Freeze record §12 was written at 01:38, before any gain was read.
- Amendment §13, the stage's one pre-unblinding amendment, was written
  after the first run halted on a guard breach. It was also written
  before any gain was read.
- Instrument:
  - search_eval.cpp e624a04d, SearchPlayer.hpp 1efba6f3;
  - binary SearchEval_669a2483;
  - judge_calib.py 33db064b, scripts/judge_calib_run.py 218eae76.
- Null contracts: equity_data/judge_calib/nulls.json (md5 2fb3991c), all
  PASS.
- Readout: equity_data/judge_calib/readout.json (md5 c57b2b5e), one run.
  N2, N3 and N6 were re-checked on all 48 units first, and all passed.

**Registered outcome: reading R-B, field dependence.**
- In its own world, on the real hands, the judge's best card gains the
  match equity the judge predicts (κ 0.95), and it saves deal points.
- With v6.2 continuing against v3-m7 anchors, which is the field the r14
  screen measured in, it saves about none. That result is inconclusive,
  not negative.
- In the prereg's words: the judge is right in its own world, but its
  preferences do not hold with v6.2 continuing against anchors.
  Judge-derived routes must be screened in the target field. T0's
  headroom is headroom against champion-like play only.

> **Follow-up (2026-12-14, field split diagnostic):** the F2 drop is
> real on 32 worlds per state and is caused by the opponents, not the
> seat (reading O; Δ_O −0.056 pts, z −5.62; Δ_S ≈ 0, SE 0.0027). Over 32
> worlds the judge still saves +0.041 pts in F2 (z 3.33), so T3's
> inconclusive +0.009 was mostly single-world noise, and arm b's F2 lead
> cost shrinks from −0.162 to −0.037 (z −1.34). See
> docs/field_split_results.md.

## What was measured
T0 Part A's D states: 10,234 states, 384 match clusters, 47,702 legal
cards.
- Each state is replayed on the true deal. Every legal card is forced
  and the deal is played out in three worlds:
  - **F1, the judge's world:** the judge's searcher, K = 1, with the
    true hands. Scored by match equity (E) and by deal points (P).
  - **F2, the screen's field:** v6.2 at the seat with zero match
    context, v3-m7 anchors elsewhere. Scored by P.
  - **F0, the actual table:** v6.1 diag on all seats with true match
    context. Scored by E and by P.
- Every gain is against the champion's card c.
  - **J** is the judge's argmax, cross-fitted between its two seeds.
  - **b** and **a** are arm b's and arm a's argmax.
- Points are reported as points saved, so positive is better.
- κ is G_F1,E(J) divided by T0's cross-fitted loss L. Mean L here is
  0.003839, against T0's 0.00384.

## Primary tests

| test | result | read |
|---|---|---|
| **T1**: κ on D | **0.952**, 95% CI [0.642, 1.273] (cluster bootstrap, 2,000, seed 20261215) | **TRACKS** (lower bound ≥ 0.5) |
| **T2**: G_F1,P(J) > 0 | **+0.087 pts** (SE 0.036), z 2.41, p 0.008 | **positive** (Holm rejects) |
| **T3**: G_F2,P(J) > 0 | +0.009 pts (SE 0.031), z 0.31, p 0.38 | **inconclusive** |

## Secondary readouts (§7, no bands)
Gains vs the champion's card, as mean (z). E is in match-equity units
and P is in points saved per state. The prediction column is the judge's
own predicted equity gain.

**Judge argmax J**

| bin (n) | predicted E | F1 E | F1 P | F2 P | F0 E | F0 P |
|---|---|---|---|---|---|---|
| D (10,234) | 0.00384 | 0.00365 (5.88) | +0.087 (2.41) | +0.009 (0.31) | 0.00340 (5.46) | +0.084 (2.42) |
| LEAD (2,760) | 0.00761 | 0.00625 (3.80) | +0.155 (1.77) | −0.032 (−0.41) | 0.00465 (2.71) | +0.105 (1.21) |
| QS-HAND (1,608) | 0.00958 | 0.00910 (3.44) | +0.206 (1.63) | +0.010 (0.08) | 0.00432 (1.56) | +0.026 (0.20) |
| REST (6,476) | 0.00188 | 0.00139 (2.41) | +0.038 (1.03) | +0.033 (1.06) | 0.00208 (3.50) | +0.068 (1.96) |

**Arm b argmax** (the r14 LB route)

| bin | predicted E | F1 E | F1 P | F2 P | F0 E | F0 P |
|---|---|---|---|---|---|---|
| D | 0.00074 | 0.00116 (2.26) | −0.013 (−0.40) | −0.036 (−1.31) | 0.00137 (2.37) | −0.027 (−0.80) |
| LEAD | 0.00198 | **0.00196 (1.33)** | −0.036 (−0.44) | **−0.162 (−2.25)** | 0.00217 (1.27) | −0.068 (−0.80) |
| QS-HAND | 0.00174 | 0.00086 (0.41) | −0.126 (−1.11) | −0.206 (−1.80) | −0.00054 (−0.21) | −0.234 (−1.95) |
| REST | 0.00019 | 0.00057 (1.29) | −0.007 (−0.22) | +0.028 (0.98) | 0.00071 (1.50) | −0.014 (−0.43) |

**Arm a argmax** (the r14 LA route)

| bin | predicted E | F1 E | F1 P | F2 P | F0 E | F0 P |
|---|---|---|---|---|---|---|
| D | 0.00068 | 0.00038 (0.71) | −0.052 (−1.62) | −0.035 (−1.27) | 0.00015 (0.26) | −0.047 (−1.46) |
| LEAD | 0.00153 | 0.00021 (0.13) | −0.131 (−1.64) | −0.163 (−2.32) | −0.00177 (−1.05) | −0.175 (−2.24) |
| QS-HAND | 0.00137 | −0.00020 (−0.09) | −0.169 (−1.39) | −0.125 (−1.13) | −0.00409 (−1.60) | −0.290 (−2.38) |
| REST | 0.00023 | −0.00006 (−0.13) | −0.029 (−0.89) | +0.006 (0.20) | 0.00055 (1.15) | +0.003 (0.09) |

**κ by bin:** LEAD 0.82 [0.42, 1.20]; QS-HAND 0.95 [0.44, 1.45]; REST
0.74 [0.16, 1.31].

**Ranking slope** (within-state realized deviation on the judge's
within-state deviation, over all legal cards; seed B instruments seed A):

| outcome | D | LEAD |
|---|---|---|
| F1 E (per equity unit) | 0.966 [0.888, 1.038] | 0.957 [0.840, 1.063] |
| F1 P (points per equity unit) | 47.2 [43.8, 50.6] | 46.5 [42.4, 50.9] |
| F2 P (points per equity unit) | 46.0 [42.7, 49.3] | 44.9 [41.1, 49.3] |

**How often the cards differ:**
- J differs from the champion's card c in 65.5% of states.
- J differs from c *and* the realized outcome differs: F1 E 27.3%, F1 P
  22.6%, F2 P 22.1%, F0 E 28.1%, F0 P 23.0%.

## What this shows (within §6)
- **The judge is calibrated in its own world.**
  - κ is 0.95, and the equity ranking slope is 0.97 with a CI covering 1.
  - Belief sampling does not misrepresent the hidden hands enough to
    matter here. R-D is ruled out for this judge on these states.
- **The judge's objective is not what breaks it.**
  - In F1, the judge's best card saves deal points as well as winning
    equity (T2 positive), so R-C does not apply.
  - The same holds at the actual table, as a secondary readout: +0.0034
    equity (z 5.46) and +0.084 points (z 2.42).
- **The field is what breaks it.**
  - With v6.2 continuing against anchors, J's saving is +0.009 points, z
    0.31.
  - The CI does not exclude a small positive effect, so this is
    "not shown", not "shown to be zero".
- **r14's routing question, the registered §7 readout:**
  - Arm b's leads gain in F1 exactly the equity the carrier check
    predicted: +0.00196 against +0.00198.
  - They save no points in any world: F1 −0.036, F0 −0.068.
  - In the screen's field, they cost **0.162 points per lead decision**
    (z −2.25). That agrees in direction with the screen's LB result
    (+0.188 points per deal worse than v6.2). No conversion from per
    decision to per deal is attempted.
  - Arm a's leads look similar: −0.163 in F2 (z −2.32), and −0.175 at the
    actual table (z −2.24).

## Interpretation beyond the registered readings (not registered)
- **J and arm b differ on points.**
  - J saves points in F1 and F0. Arm b gains equity there but saves no
    points.
  - One possible account: arm b imitates the judge's equity preference
    on leads without the part of it that saves points.
  - This is unregistered and rests on secondary readouts.
- **The ranking slope and the argmax gain disagree.**
  - The slope in F2 (46.0 points per equity unit) is nearly the slope in
    F1 (47.2). So across all legal cards, the judge's ranking predicts
    points in the screen's field almost as well as in its own.
  - What fails to transfer is the small gap between the judge's best
    card and the champion's card.
  - A plausible reading is that the slope is driven by large gaps, such
    as clear blunders, which cost points in every field. The fine
    distinctions the routes exploit are the field-specific part.
  - This is a hypothesis, untested.

## What it does not show
- **Why F2 differs.**
  - F2 changes two things at once: v6.2 continues at the seat without
    match context, and the other three seats are v3-m7 anchors.
  - This design cannot say whether the seat's continuation or the
    opponents cause the field dependence.
- **Anything beyond this setup.** One set of states (T0's D, v6.1 diag
  self-play) and one judge configuration (K = 256, two seeds). Nothing
  about human opponents or other judges.

## Run record
- **First build, 35cd69de.** Single-row CPU forwards, 16 s per state,
  about 28 h. Set aside unused in equity_data/judge_calib/old_35cd69de/.
- **Speed-up, 25bbf0e6 (§12).**
  - The play-outs were batched on CUDA behind an exact-argmax guard.
  - The run went at low priority and halted at u036. The verified maximum
    |CUDA − CPU| difference was 2.47e-4, above the 1e-4 limit, with 0
    argmax mismatches.
  - 37 units had finished. Their outputs are set aside in
    equity_data/judge_calib/old_25bbf0e6/.
- **Amended guard, 669a2483 (§13).**
  - The changes: fallback threshold 1e-2, breach limit 1e-3, 1,000
    verified rows per net per process.
  - Null contracts rerun and all passed. All 48 units were rerun at full
    speed, 2 wide, with no breach.
  - Over the 48 units:

    | net | rows | sent to CPU | rows verified | largest verified difference | argmax mismatches |
    |---|---|---|---|---|---|
    | diag | 1,772,265 | 4,971 | 48,000 | 2.47e-4 (u036 again, so deterministic) | 0 |
    | screen | 360,394 | 981 | 48,000 | 7.0e-5 | 0 |

- **§13 exactness check.** All 38 first-run outputs are byte-identical to
  their reruns. That covers u000–u035, u037, and u036's unrenamed
  output.
- Timings are in docs/speed_ledger.md.

## Files
- equity_data/judge_calib/readout.json, nulls.json (tracked).
- Untracked and gitignored:
  - units/uNNN.cal, 48 files, 49 MB;
  - the unit logs;
  - n1_u000.tbk, n4_cpp.csv;
  - run.log, chain3_driver.out;
  - the two old_* folders.
