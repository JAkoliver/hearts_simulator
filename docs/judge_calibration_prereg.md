# Judge calibration check — pre-registration (SIGNED)
# Do the search judge's card rankings predict what actually happens on the true deal?

Drafted and signed 2026-12-14. Nothing in this document had been run at
signature. Halt-default and docs/experiment_rules.md apply.

## 1. Why this check exists
Three recent results rest on one instrument, the **judge**: the served
match-aware flat searcher (search trace 3a2abd36 + equity model efdfee07,
K = 256, two seeds per state).
- T0 (docs/information_audit_t0_results.md) used it to measure the
  champion's headroom: +0.00384 equity per decision, with leads 53% and
  Q♠-in-hand 39% of the loss.
- The carrier check (docs/information_carrier_check_results.md) used it to
  rate arm b's leads above the champion's (+0.00198 per lead, z 3.7).
- League r14 (docs/lead_routing_r14_results.md) routed v6.2's ordinary
  leads to arm b on that basis. In neutral raw play this was **+0.188
  points per deal worse** (z +3.72). Arm a's leads were +0.054 (z +1.10).

So the judge's single-decision preference did not carry into deal points
in that test. Nobody has checked the judge against outcomes on **true**
deals. (Prior-record check, 2026-12-14: no verdict file and no results
doc compares judge values with realized outcomes. Round 12′'s "stage 0
oracle calibration" measured seed self-agreement only.)

The judge's value for a card is an average over K sampled hidden-hand
worlds. In each world all four seats play the rest of the deal with the
judge's rollout policy, and the end of the deal is scored in **match
equity**, P(place 1st) given the match totals. That leaves at least four
places where its rankings and the r14 screen could part company. The
design below separates them:
1. **Belief:** the sampled worlds may not resemble the true deal.
2. **Objective:** the judge maximizes P(1st), not expected points. The
   match-aware searcher is known to trade mean placement for wins
   (N = 8000 validation, 2026-07-27: P2 converted into both P1 and P4).
   The r14 screen counts deal points with no match context.
3. **Field:** the judge assumes champion-like play by everyone after the
   decision. The screen has v6.2 continuing against three v3-m7 anchors.
4. **Composition:** r14 routed every ordinary lead, and the effects of
   several routed leads in a deal compound. This check scores one
   decision at a time, so it can only point at (4) by elimination.

## 2. States and judge values (FIXED; already exist)
The **D states** of T0 Part A: equity_data/t0_audit/partA/*.tbk, 48 units
of 8 self-play matches of the v6.1 diagnostic trace (6971d311), every
non-passing decision with ≥ 2 legal cards sampled 1-in-N, judged with two
independent seeds (A, B). D = gate off: **10,234 states** (LEAD 2,760,
QS-HAND 1,608), 384 match clusters, 47,702 legal cards in all. No new
judging is done. The judge values were read in T0 and in the carrier
check, so they are not blind. What is new and blind is the realized
outcome of every legal card on the true deal.

Part A is deterministic: each unit is SearchEval `--threat-bank` with a
fixed seed, the diagnostic trace plays argmax, and judging never changes
play (search_eval.cpp). Every judged state can therefore be regenerated
exactly, with the true hidden hands.

## 3. Realized outcomes (three continuation worlds)
On each regenerated D state, each legal card a is forced. The rest of the
deal is then played out on the **true** hands, deterministically (argmax
policies), in three worlds:

| world | deciding seat after a | other three seats | context | outcomes |
|---|---|---|---|---|
| **F1: the judge's world** | judge rollout policy (3a2abd36) | same | true match totals, as the judge | E1 = equity (the judge's own scoring: exact placement if the match ends, else equity-net P(1st)); P1 = deal points |
| **F2: the screen's world** | v6.2, C++ trace 228c8f35 | v3-m7 anchor (legacy_v3_pass238/…milestone7.pt) | zero match context, as neutral_raw_eval | P2 = deal points |
| **F0: the actual table** | v6.1 diagnostic trace | same | true match totals | E0, P0 (null contract N3 and secondary only) |

F1 is the judge's own rollout function evaluated on one world, the true
one. It is implemented by running the judge's own SearchPlayer code with
K = 1 and the determinization set to the true hands. The judge is
therefore unbiased for F1-equity if, and only if, its sampled worlds are
representative of the true deal (point 1 in §1).

Sign convention: everything is reported as **gain**, so higher is better
for the deciding seat. For equity that is E itself; for points it is −P.

## 4. Quantities
For each state, c is the champion's card (act_champ), and the compared
cards are:
- **J:** the judge's argmax, **cross-fitted**: J_A from seed A and J_B
  from seed B, with each one's realized gain averaged. The realized
  outcome is independent of both seeds, so there is no winner's curse.
  The prediction is T0's cross-fitted loss L for the state.
- **b:** arm b's argmax (8b1d1551), recomputed with carrier_check.py's
  code. The four action vectors must hash to 9349ea42 (N5). The
  prediction is the carrier check's per-state Δ_b = Q̄(b) − Q̄(c).
- **a:** arm a's argmax (act_arma); the prediction is Δ_a.

Realized gain in world F for card x: **G_F(x) = mean over states of
[R_F(x) − R_F(c)]**, zero where x = c, SE clustered by match (CR0 with
the G/(G−1) correction, as T0).

**Calibration ratio** (F1 equity only, where units match):
**κ = G_F1,E(J) / mean L** on the same states. 95% CI from a match-cluster
bootstrap (2,000 resamples, seed 20261215, percentile).

## 5. Primary tests and bands (registered before any outcome)
- **T1, the judge in its own world (band):** κ on D.
  - TRACKS: CI lower bound ≥ 0.5.
  - FAILS: CI upper bound ≤ 0.25.
  - PARTIAL: anything else.
- **T2, objective:** G_F1,P(J) > 0 on D. Does the judge's best card save
  deal points in its own world?
- **T3, screen field:** G_F2,P(J) > 0 on D. Does it save deal points with
  v6.2 against the anchors?

T2 and T3 are one-sided z tests with Holm over the two at family-wise
α = 0.05. Each is read three ways: **positive** (rejects), **negative**
(z ≤ −1.645), **inconclusive** (otherwise).

## 6. What results are allowed to mean
- **R-A (T1 TRACKS, T2 and T3 positive):** at single decisions, the
  judge's rankings predict deal points, even in the screen's field. r14's
  failure then lies in composition (point 4) or in the lead bin
  specifically (see the §7 readouts), not in the judge as such.
- **R-B (T1 TRACKS, T2 positive, T3 not positive):** field dependence.
  The judge is right in its own world, but its preferences do not hold
  with v6.2 continuing against anchors. Judge-derived routes must be
  screened in the target field. T0's headroom is headroom against
  champion-like play only.
- **R-C (T1 TRACKS, T2 not positive):** objective mismatch. The judge's
  best card wins equity without saving points. Deal-point screens cannot
  confirm judge-derived routes, nor refute them. A route built on this
  judge needs a match-equity gate.
- **R-D (T1 FAILS):** the judge's own expectations do not hold on true
  deals. Belief sampling misrepresents the hidden hands. T0's headroom map
  and the carrier check overstate. Any judge-based route needs a better
  judge first.
- **R-E (T1 PARTIAL):** reported with its CI. T2 and T3 are still read as
  above, but they are labelled conditional.
- No claim about the information route, human opponents or other
  judges. One set of states (T0's), one judge configuration.

## 7. Secondary readouts (reported, no bands)
- All of G for J, b and a × {F1-E, F1-P, F2-P, F0-E, F0-P} × bins {D,
  LEAD, QS-HAND, REST}, each beside its prediction. The r14 question is
  **G_F2,P(b) on LEAD** (the routing that failed), with G_F1,E(b) on
  LEAD next to it. The carrier check's +0.00198 is the prediction to set
  against it.
- κ on LEAD and on QS-HAND.
- **Ranking slope:** within-state realized deviation regressed on the
  judge's within-state deviation, over all legal cards, with seed B
  instrumenting seed A (errors-in-variables). Reported for F1-E, F1-P and
  F2-P, on D and LEAD.
- The share of states where J ≠ c and the realized outcomes differ.

## 8. Instruments and null contracts (all before any outcome is read)
New code, md5s recorded at freeze:
- **SearchEval `--judge-calib` mode** (search_eval.cpp). It replays a
  Part A unit with the identical selection rule, and at each picked
  decision writes the state key (unit seed, decision index, match, deal,
  seat), the obs, the mask, act_champ, act_arma and act_ens, and, per
  legal card, E1, P1, P2, E0 and P0.
- A `SearchPlayer::Config` option `true_hands` (off by default): use the
  env's true hidden hands as the single determinization.
- **judge_calib.py:** reader, joins and the analysis.

Null contracts (halt on any failure):
- **N1, judge unchanged:** the rebuilt binary in `--threat-bank` mode
  reproduces Part A unit u000's first 30 states bitwise
  (`--bank-max-states 30`).
- **N2, replay:** for all 48 units, the calib records match the Part A
  tbk records state for state. Key, obs, mask, totals, act_champ,
  act_arma and act_ens are bitwise equal, and the record counts are equal.
- **N3, F0 reproduces history:** for the card actually played (act_ens),
  F0's deal points equal the replayed match's actual deal scores, on
  every state.
- **N4, F2 policies match the screen:** C++ F2 seats (v6.2 at the seat,
  three anchors, passing off, zero context) and Python neutral_raw_eval
  seats play the same 200 deals from the same seed. Per-deal points must
  be equal. If the deal streams cannot be aligned, the fallback set here
  applies: on 2,000 C++ states, C++ and Python argmax must agree on
  ≥ 99.9%, with every disagreement a near-tie (top-2 logit gap < 1e-4).
- **N5, arm b's actions:** the recomputed champ/a/b/c action vectors hash
  to 9349ea42.
- **N6, true_hands:** with the option on, on 50 states the true hands
  pass the sampler's own consistency check (hand sizes, observed voids,
  passed cards). With the option off, N1 covers everything.
- **N7, non-vacuity:** on the null run's first unit, realized outcomes
  differ across legal cards on > 10% of states. Only this share is read,
  never any gain.

## 9. Power (estimates, not ledger figures)
The realized spread is not measured yet. The judge's own figures bound
it: per-card SE 0.0033 at K = 256 implies about 0.053 equity SD per
world. With paired differences, zeros where x = c and 10,234 states:
- SE of G_F1,E(J) on D is at most about 0.0005, so κ's SE is at most
  about 0.13 against a mean L of 0.00384. T1's bands are reachable.
- On LEAD, L is 0.0076 and the SE at most about 0.001.
- **The r14 readout is weak:** G_F2,P(b) on LEAD has a prediction of a
  few hundredths of a point per state against an SE of about 0.04
  points. It may well be inconclusive, which is why it is secondary.

## 10. Cost
No ledger row exists for this configuration, so a pace probe sets the
quote at freeze: one unit, timed, with no outcome read. The work is
deterministic replay of 384 matches, plus about 47,700 forced cards × 3
worlds of single-deal rollouts, plus the F1 K = 1 SearchPlayer calls. It
runs 2-wide and no judging is repeated. The expectation, to be replaced
by the probe, is a few hours. The build and nulls take under an hour of
my time plus N1's ~15 min of compute.

## 11. Execution
0. USER SIGNS → build → freeze record: md5s of the code and the binary,
   N1–N7, the pace probe and the quote.
1. Preflight + the user's mode → 48 calib units (resumable; r9_STOP is
   honoured).
2. judge_calib.py run → T1–T3 → reading → results doc and ledger row.
   Promotion is not in scope: this check routes research only.

## Signature
Signed: the user, 2026-12-14 00:35 PST ("sign it and commit it locally"),
on the draft as presented: the T0 Part A D states, the three
continuation worlds F1, F2 and F0, the primary tests T1 (κ bands), T2
and T3 (Holm), readings R-A to R-E, the secondary readouts, and null
contracts N1–N7. No mode was given at signature; each launch takes the
user's mode at preflight. The freeze record follows as §12, before any
outcome is read.

## 12. Freeze record (2026-12-14 01:38 PST, before any gain is read)
- **Code:**
  - SearchPlayer.hpp 1efba6f3: adds `Config::true_hands` (off by
    default), `ActionStats::pts`, `TrueHands()` and
    `TrueHandsConsistent()`.
  - search_eval.cpp 360888ee: adds `--judge-calib` and `--calib-n4`, the
    `GuardedNet` exact-argmax guard and the `CalibRow` input builder.
  - Binary build/Release/SearchEval_25bbf0e6.exe.
  - judge_calib.py 33db064b; scripts/judge_calib_run.py 1ec254a3.
- **Nets:**
  - diag 6971d311, search 3a2abd36, equity efdfee07;
  - v6.2 trace 228c8f35 (eager d6990fa1 on the Python side of N4);
  - anchor 2e1f46e2, fed the 238-wide prefix as neutral_raw_eval does.
  - T0's binary 21de1c85 is kept as build/Release/SearchEval_21de1c85.exe.
- **Speed-up, an implementation change made before any gain was read:**
  - **Why.** The first build, 35cd69de, took 16 s per state, about 28 h
    for the 48 units at 2-wide. Its single-row CPU forwards of the
    3-net ensembles took about 98 ms each. CPU batching was no faster
    and not bitwise.
  - **What runs where.** The F0 and F2 play-outs now run every legal
    card in lockstep, with diag and v6.2 forwards batched on CUDA. The
    replay's non-picked decisions also use CUDA. Picked decisions keep
    the original CPU path, so their records stay Part A's bitwise (N2).
    Anchor decisions stay CPU single-row.
  - **Exact-argmax guard.**
    - A CUDA row whose top-2 legal-logit gap is below 1e-3 is
      recomputed on the CPU single-row path, and that argmax is used.
    - Measured |CUDA − CPU| legal-logit error is at most 2.5e-5 (Python,
      240 Part A states). The guard's threshold is 40× that error, so
      every decision equals the CPU reference.
    - Each process also verifies its first 300 rows per net on the CPU.
      It exits with an error if the maximum difference exceeds 1e-4 or
      any argmax disagrees.
    - allowTF32CuBLAS is logged by each unit, and the guard covers it
      either way.
  - **F1 is unchanged.** It is the judge's own SearchPlayer on its
    backend, with K = 1 and the true hands.
  - The progress line's "gated seen" counter is no longer incremented
    on the fast path. It only feeds stderr progress lines and never
    affects selection or any record.
  - The 35cd69de outputs are set aside, unused, in
    equity_data/judge_calib/old_35cd69de/.
- **Correction to N4's wording:** neutral_raw_eval plays with passing ON
  (the bindings' default), not "passing off" as §8 says. N4 matched the
  screen as it actually runs, which is the contract's stated intent ("as
  neutral_raw_eval").
- **Null contracts** (equity_data/judge_calib/nulls.json 906e2ee6), all
  PASS:
  - **N1:** the 25bbf0e6 `--threat-bank` run reproduces Part A u000's
    first 30 states (60 records, 242,912 bytes) bitwise. It also passed
    on 35cd69de.
  - **N2, N3, N6** on probe unit u000 (268 states, 4,314 eligible
    decisions, as in Part A):
    - every record field is bitwise Part A's;
    - F0's played card reproduces the actual deal score on all 268
      states;
    - N6: 50 of 50 true-hands consistency checks pass.

    The run re-checks N2, N3 and N6 on all 48 units before any readout.
  - **N4:** C++ guarded F2 seats vs Python neutral_raw_eval seats on 200
    deals, seed 5,570,000. 0 deal mismatches; C++ file 7beba6f0. The
    seed was unused in the repo before this (audited). The C++ guard
    sent 1 of 3,050 rows to the CPU; verified max diff 1.9e-5.
  - **N5:** the recomputed champ/a/b/c actions hash to 9349ea42…,
    equal to the carrier check's.
  - **N7:** realized outcomes differ across legal cards on 60.1% (E1),
    58.6% (P1) and 57.8% (P2) of u000's states. That share is the only
    outcome quantity read.
- **Pace probe:** unit u000, mode "low priority", **168 s**. Guard: diag
  46,269 rows with 20 CPU fallbacks, screen 9,479 rows with 6, verified
  max diff 2.1e-5 and 2.3e-5, 0 argmax mismatches. **Quote for the
  remaining 47 units at 2-wide: about 70 min** (47 × 168 s / 2, plus
  preflights).
- u000.cal (59ad68fd) is the probe's output and counts as unit 0 of the
  run. Bootstrap seed 20261215 was unused before this (audited).

## 13. Amendment (2026-12-14, before any gain is read; this stage's one pre-unblinding amendment)
- **Trigger.** The first full run (binary 25bbf0e6) halted at unit u036
  under §12's breach rule. That unit's first 300 diag rows showed a
  maximum |CUDA − CPU| legal-logit difference of 2.47e-4, above the 1e-4
  limit. There were 0 argmax mismatches. Every other finished unit stayed
  at or below 3.5e-5.
  - §12's safety argument assumed an error of at most 2.5e-5. u036 showed
    an error 10× larger, so that argument no longer covers the rows that
    were not verified.
  - Nothing realized was read. The only quantities looked at were the
    guard counters in the unit logs.
- **Change.** Only the guard's three constants change (search_eval.cpp
  e624a04d; binary build/Release/SearchEval_669a2483.exe;
  SearchPlayer.hpp unchanged at 1efba6f3):
  - fallback threshold 1e-3 → **1e-2**, 40× the worst error now seen,
    the margin §12 intended;
  - breach limit on verified max |diff| 1e-4 → **1e-3**, with 0 argmax
    mismatches still required;
  - verified rows per net per process 300 → **1,000**.
- **Rerun.** The null contracts (N1, N4, and the probe for N2, N3, N6,
  N7) and all 48 units are rerun on 669a2483, at full speed (the user's
  mode), at most 2 wide.
  - The 25bbf0e6 outputs are set aside, unused, in
    equity_data/judge_calib/old_25bbf0e6/. They comprise u000–u035 and
    the unrenamed u036 and u037 .tmp files.
  - Only the amended run is analysed.
- **Exactness check against the first run.** After the rerun, each of
  the 37 units the first run completed (u000–u035, u037) is compared
  byte for byte with its rerun. Identical files show the first run was
  exact too. Any difference is recorded, and the amended run still
  stands.
