# League round 14 — lead routing — results (2026-12-13)

Prereg: docs/lead_routing_r14_prereg.md, signed 2026-12-13 15:07 PST;
freeze record §10 written 15:22 before any outcome was read. Screen:
scripts/r14_stage1.py (md5 499d0461), mode "low priority" (BelowNormal),
8 workers, 15:22–18:07. Verdict:
equity_data/verdicts/r14_stage1_screen.json (md5 0e09764c).

> **Follow-up (2026-12-14, judge calibration check):** on T0's states the
> judge is calibrated in its own world (κ 0.95, TRACKS) and its best card
> saves deal points there (T2 positive), but not with v6.2 continuing
> against anchors (T3 inconclusive): reading R-B, field dependence. Arm
> b's leads gain the predicted equity (+0.00196 vs +0.00198) yet cost
> 0.162 points per lead decision in the screen's field (z −2.25). See
> docs/judge_calibration_results.md.

**Registered outcome: the screen closes the round.** Neither candidate
meets the strength bar S (z ≤ −1.645), so neither is eligible, nothing
is selected, and the §5 battery (match gate, defense NI, guard) does not
run. v6.2 stays champion. Leads stay with the champion.

The direction matters as much as the verdict. The arm b candidate (LB)
is not merely flat: it is clearly **worse** than v6.2. The search judge
rated arm b's leads above the champion's in the information carrier
check, and match play says the opposite.

## The numbers
Neutral raw strength: paired deal points vs v6.2, each seat vs 3 × v3-m7
anchors, 10,000 deals per candidate on identical deals (two 5,000-deal
units, seeds 1,300,000,000 and 1,400,000,000, 10 shards each).
**Negative = candidate better.**

| candidate | lead net | Δ pts/deal (SE) | z | S (z ≤ −1.645) |
|---|---|---|---|---|
| LA | arm a (a9653255) | +0.054 (0.049) | +1.10 | no |
| LB | arm b (8b1d1551) | **+0.188 (0.051)** | **+3.72** | no |
| LB − LA, paired | | +0.135 (0.049) | +2.75 | (LB not better) |

The two units agree: LA +0.041 (0.069) and +0.066 (0.069); LB +0.185
(0.071) and +0.191 (0.072).

Clone defense (1,000 matches per attacker, seed block 760,000,000, CRN;
Δ = candidate's moons conceded per match − v6.2's; bar D: Δ ≤ +0.10 on
both attackers):

| candidate | sel v2: moons/match (Δ, SE) | sel v1: moons/match (Δ, SE) | D |
|---|---|---|---|
| v6.2 (base) | 0.457 | 0.464 | |
| LA | 0.478 (+0.021, 0.022) | 0.473 (+0.009, 0.022) | yes |
| LB | 0.461 (+0.004, 0.023) | 0.505 (+0.041, 0.023) | yes |

Both pass D, so the round fails on strength alone. LB's +0.041 against
sel v1 has a 95% CI of [−0.004, +0.086]: under the bar, not clearly
zero.

## What this shows (within §6)
- **Handing v6.2's ordinary leads to either student does not make it
  stronger.** Arm a's leads are within noise of v6.2's own, leaning
  worse. Arm b's leads cost about 0.19 points per deal, from one
  decision type (about a quarter of decisions).
- **The judge's lead preference does not carry into match play.** The
  carrier check had arm b gaining +0.00198 equity per lead decision by
  the judge (z 3.7) and arm a +0.00153. Here the ordering by deal points
  is v6.2 > LA > LB, the reverse for arm b.
- This is the §6 branch "for both students, their weakness in what
  follows a lead (or the judge's partiality to its own family)
  outweighs the lead gain". The screen cannot say which, and two further
  explanations are open (below). **None of them was tested here.**
  - *Judge partiality.* Arm b was distilled to imitate the judge's
    family of search targets, and the judge scores closeness to its own
    choices.
  - *Continuation mismatch.* The judge values a lead with its own search
    playing what follows. In LB, everything after the lead is v6.2's.
    A lead that suits the search's plan may suit v6.2's play badly.
  - *Opponent field.* The carrier check scored T0's Part A states. The
    screen plays against v3-m7 anchors. Leads that are good in one
    field may not be in the other.
  - *Measurement scale.* A per-decision judge gain of ~0.002 equity
    with an SE of ~0.0005 was the whole of the case. The judge's
    absolute calibration against deal points was never checked.

## What it does not show
- Nothing about the information route as such. The carrier check's b − c
  confound (architecture as well as inputs) still stands, and this round
  did not test it.
- Nothing about Q♠-in-hand routing, which was not a candidate.
- One draw per student recipe. Nothing about human opponents.

## Caveat for later work
The search judge's single-decision equity is not a safe proxy for match
strength at leads. Any future screen that relies on that judge should
have a match-play check before it routes anything.
docs/information_carrier_check_results.md carries a pointer here.

## Next (the user chooses; nothing drafted)
§6 lists the options: Q♠-in-hand routing, a lead specialist trained for
the role (program §4.2.2 with the default frozen), or the O2 branch. On
this result, any route that trusts the judge's per-decision ranking
should first measure how the judge's rankings track deal points.

## Files
- Candidates (untracked weights): equity_data/r14/r14_LA_ensemble.pth
  fc04eddc (trace 211daf92), r14_LB_ensemble.pth a10fbb2d (trace
  1c7f4ce7).
- Unit diffs and JSONs: equity_data/r14/strength_{LA,LB}_u{0,1}.{npy,json}.
- Probes: equity_data/r14/vecprobe_shooter_sel_v{1,2}.{csv,json}.
- Logs: equity_data/r14/stage1.log, validate.log, assemble.log.
- Timings: docs/speed_ledger.md, 2026-12-13 r14 row.
