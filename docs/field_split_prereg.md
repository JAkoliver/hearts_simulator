# Field split diagnostic — pre-registration (SIGNED)
# Is the judge's lost edge in the screen's field caused by the opponents or by the seat's own continuation?

Drafted and signed 2026-12-14. Nothing in this document had been run at
signature. Halt-default
and docs/experiment_rules.md apply. It reuses the judge calibration
instrument (docs/judge_calibration_prereg.md §8, §12, §13) and the T0
Part A states.

## 1. Why this check exists
The judge calibration check (docs/judge_calibration_results.md) read
**R-B, field dependence**. On T0's 10,234 D states, the judge's
cross-fitted best card J saves points against the champion's card c in
two worlds, and not in the screen's:
- in the judge's own world (G_F1,P(J) = +0.087, z 2.41);
- at the actual table, F0 (+0.084, z 2.42, secondary);
- not in the screen's field, F2 (+0.009, z 0.31).

F0 and F2 differ in **two** things at once, and that test cannot say
which one costs the edge:

| | deciding seat after the forced card | other three seats |
|---|---|---|
| F0, the actual table | v6.1 diag trace, true match context | v6.1 diag trace, true match context |
| F2, the screen's field | v6.2 trace, **zero** match context | **v3-m7 anchors** |

The two readings route to different programs:
- **Opponents.** If swapping the opponents costs the edge, field
  diversity is the lever. Training and gating against a mixed field
  (docs/mixed_eval_field_sketch.md; league PPO for ordinary play) is the
  next program.
- **Seat.** If swapping the seat's own continuation costs it, R-B is
  largely about how the screen plays the candidate: a match-aware choice
  continued by a context-free player. That calls for fixing the screen,
  not for a new training field.

Prior-record check (2026-12-14): no verdict file or results doc splits a
field into seat and opponents. The closest is r11's shooter-mixed NI
field, which is a gate field, not a decomposition.

## 2. States and judge values (FIXED; already exist)
The same 10,234 D states as the calibration check: T0 Part A, 48 units,
384 match clusters (LEAD 2,760, QS-HAND 1,608). Each state carries:
- the judge's cross-fitted argmax J_A, J_B;
- the champion's card c (act_champ);
- arm b's and arm a's cards (N5 hash 9349ea42).

No new judging is done.

## 3. The 2×2 of continuation fields
On each state, each legal card a is forced. The rest of the deal is then
played out, with argmax policies, in four fields:

| field | deciding seat (S) | other three seats (O) |
|---|---|---|
| **F0** = (table, table) | v6.1 diag 6971d311, true context | v6.1 diag, true context |
| **F3** = (screen, table) | v6.2 trace 228c8f35, zero context | v6.1 diag, true context |
| **F4** = (table, anchors) | v6.1 diag, true context | v3-m7 anchor, 238 prefix |
| **F2** = (screen, anchors) | v6.2, zero context | v3-m7 anchor, 238 prefix |

The seat factor S bundles two differences: the net (v6.2 against v6.1,
the same three nets with a different tier-2 threshold, 0.17) and the
context (zero against true). The context is the large one. This design
does not separate them, and §6 says so.

### Worlds per state
Each field is played on **M worlds** per state. World 0 is the **true
deal**. Worlds 1 to M−1 are hidden-hand samples from the judge's own
sampler (SearchPlayer::SampleHands).
- **Seeds:** a fixed seed per (unit, decision index), from a fresh seed
  block audited unused at freeze.
- **Common random numbers:** all four fields and all legal cards use the
  same M worlds.
- **Why sampled worlds are valid:** T1 of the calibration check found
  the judge's belief calibrated (κ 0.95, CI [0.64, 1.27]). Sampled worlds
  are then a valid, much less noisy estimate of the expected outcome
  given what the seat knows.
- **Nested seeds.** World w's seed does not depend on M, so the worlds for
  any M are the first M of a longer list.
- **M ≥ 8, chosen by the rule in §10** from measured variance, before any
  gain is read.

Outcome: **deal points P** for the deciding seat in every field, the only
currency all four share. Match equity under the true totals (the
calibration check's CalibEquity) is recorded as a secondary.

**Blindness.** On world 0, F0 and F2 for J are already read; the
calibration check reported them. Worlds 1 to M−1, all of F3 and F4, and
every contrast below are new and blind.

## 4. Quantities
- **Gain of the judge's card in field W:** G_W(J) = mean over states of
  [−P_W(J) + P_W(c)], averaged over the M worlds within a state.
  - J is cross-fitted (J_A and J_B averaged), as in the calibration check.
  - Points saved, so higher is better.
  - SE clustered by match (CR0 with G/(G−1)).
- **Effects:**
  - **Opponent effect:** Δ_O = ½[(G_F4 − G_F0) + (G_F2 − G_F3)].
  - **Seat effect:** Δ_S = ½[(G_F3 − G_F0) + (G_F2 − G_F4)].
  - **Interaction:** I = (G_F2 − G_F4) − (G_F3 − G_F0).
  - Each is a per-state paired contrast with the same clustered SE.
- **Total:** Δ_T = G_F2 − G_F0, the drop the calibration check saw on
  world 0, here on M worlds. Δ_T = Δ_O + Δ_S exactly.

## 5. Primary tests (registered before any outcome)
- **P0, existence (gate):** Δ_T < 0, one-sided z at α 0.05 on D.
  - If P0 does not reject, the drop seen on world 0 does not hold up on
    M worlds. The study reads **Z** (§6) and Q1 and Q2 are reported as
    secondary only.
- **Q1, opponents:** Δ_O < 0.
- **Q2, seat:** Δ_S < 0.
- Q1 and Q2 are one-sided z tests with Holm over the two, at family-wise
  α 0.05. They are read only if P0 rejects.
- Each test is read three ways:
  - **positive:** rejects;
  - **wrong-sign:** z ≥ +1.645;
  - **inconclusive:** otherwise.

## 6. What results are allowed to mean
- **Z (P0 not rejected):**
  - The F0 → F2 drop is not reproduced with M worlds. R-B's field
    dependence may have been world-0 noise; its SE was about 0.04.
  - Routing: judge-derived routes are not ruled out by field dependence.
    The next step is a judge-route screen in the target field, not this
    decomposition.
- **O (Q1 positive, Q2 not positive):** opponent-driven.
  - The judge's edge is an edge against champion-like opponents.
  - Field diversity is the lever. This supports the mixed-field program:
    the evaluation field first, then league PPO for ordinary play.
- **S (Q2 positive, Q1 not positive):** seat-driven.
  - The edge is lost when the deciding seat continues without match
    context, or as v6.2 rather than v6.1. That bundle is not split here.
  - The neutral raw screen understates match-aware choices. Screens for
    judge-derived routes must give the candidate its match context.
    Re-test before building new fields.
- **OS (both positive):** both matter. The effect sizes are reported side
  by side; neither program is preferred by this check alone.
- **N (P0 rejects, neither Q positive):**
  - The drop is real but not attributable to one factor at this power.
  - I is reported. A large I means only the combination costs the edge.
  - No routing claim.
- **Out of scope:**
  - human opponents, other judges, or opponents other than v3-m7;
  - which part of S, net or context, matters.
  - One set of states, one judge configuration.

## 7. Secondary readouts (reported, no bands)
- G_W for J, b and a in all four fields × bins {D, LEAD, QS-HAND, REST}.
  - The r14 line is **b on LEAD** across F0, F3, F4 and F2.
  - Arm a on LEAD and QS-HAND is reported beside it. Its F0 cost was
    −0.175, z −2.24, in the calibration check.
- Δ_O, Δ_S and I by bin.
- World-0-only versions of every primary, to tie back to the calibration
  check's numbers.
- The same contrasts in match equity (true totals), all four fields.
- The ranking slope (seed B instruments seed A) for all four fields on D
  and LEAD. In the calibration check, F0 and F2 slopes were nearly equal.
- The within-state correlation of world outcomes, i.e. how much M bought.

## 8. Instruments and null contracts (all before any outcome is read)
**New code** (md5s at freeze): a `--field-split` mode in search_eval.cpp
on top of e624a04d. It:
- reuses the calibration replay, the GuardedNet exact-argmax guard at §13
  settings (fallback 1e-2, breach 1e-3, 1,000 verified rows per net per
  process) and CalibEquity;
- adds the generic (S, O) continuation and the M-world loop;
- writes one record per state: the key, act_champ/arma/b1/ens, and P and
  E for each legal card × field × world.

The analysis goes in a new field_split.py, which reuses
judge_calib.py's loaders and clustering.

**Null contracts** (halt on any failure):
- **N1, replay:** for all 48 units, the base fields equal the calibration
  .cal records bitwise (key, obs, mask, totals, acts).
- **N2, corners reproduce:** on world 0, the generic code's F0 and F2
  reproduce the calibration check's stored P0 and P2 bitwise, for every
  legal card on every state. This also proves the generic (S, O) path.
- **N3, history:** on world 0, F0 at act_ens equals the actual deal score
  (the calibration check's N3).
- **N4, world 0 is the truth:** world 0's hands equal TrueHands(env) on
  every state. On 50 states, worlds 1 to M−1 pass TrueHandsConsistent
  (the same checks as the calibration check's N6).
- **N5, common random numbers:** the M worlds of a state are identical
  across fields and cards (hash per state). Two runs of unit u000 are
  byte-identical.
- **N6, guard:** no breach in any unit (calibration §13 rule).
- **N7, non-vacuity:** on the null run's first unit, F3 and F4 outcomes
  differ across legal cards on > 10% of states. Only this share is read.
- **Seed audit:** the world-sampling seed block is unused in the repo
  before this.

## 9. Power (estimates, not ledger figures)
- On world 0 alone, the calibration check had SEs of 0.031 (F2) and
  0.035 (F0) for G_P(J), and a total drop of 0.075.
- If the effect is all one factor, world 0 alone gives that factor
  z ≈ 2. If it splits evenly, each factor gets z ≈ 1. That is too weak,
  hence M worlds.
- With M = 8 and weakly correlated worlds, the per-field SE could fall
  toward 0.031/√8 ≈ 0.011. The contrasts' SEs would be of that order.
- How far M helps depends on the within-state correlation of world
  outcomes. The §10 rule measures it on u000 before choosing M, and §7
  reports it for the full run.

## 10. Cost and the choice of M
- There is no ledger row for this configuration.
- The nearest measured row is the calibration run: 47 units in
  2 h 20 m at full speed, 2-wide, about 351 s per unit. That run had 2
  lockstep play-out fields of 1 world each, plus F1's K = 1 search calls.
- This study drops F1 and plays 4 fields × M worlds. The work per state
  grows by roughly 2M, and batching absorbs part of that; how much is
  not measured.
- **A pace probe on one unit sets the quote at freeze.**
- **What a larger M buys.**
  - The SE of every contrast has two parts:
    - *between-state* variance: which states, and whether J differs
      from c there;
    - *within-state* variance: the luck of the hidden hands.
  - More worlds shrink only the second part: SE(M)² ≈ a + b/M, where a
    is the between-state part and b the within-state part.
  - So precision improves quickly at first and then flattens toward
    √a, which no M can beat.
  - Larger M does not remove any bias. Sampled worlds rest on the
    judge's belief being calibrated (T1).
  - Beyond the knee, only more states would help. That would need new
    K = 256 judging and is out of scope here.
- **The M rule (signed; decided before any outcome is read).** The pace
  probe runs unit u000 with M₀ = 32 worlds.
  - The script m_select (frozen at freeze) reads only the variance of
    the per-state contrasts Δ_O and Δ_S for J. It never reads or prints
    a mean, a sign or a z. Its output is a, b, the SE ratio curve, and
    the chosen M.
  - Method: for each M in {1, 2, 4, 8, 12, 16, 24, 32}, it takes the
    first M worlds and computes the state-level variance of the mean
    contrast. It fits a + b/M by least squares on both contrasts and
    takes the larger b/a of the two.
  - **M is the smallest value in {8, 12, 16, 24, 32} with SE(M)/SE(∞)
    ≤ 1.05**, i.e. b/(a·M) ≤ 0.1025. If none qualifies, M = 32.
  - The floor is 8 (the user's preference) and the cap is the probe's
    32. The user accepted a longer run for quality, so no time limit
    caps M. The quote is still recorded at freeze.
  - u000's M₀ = 32 worlds are reused, truncated to the chosen M, so no
    data is thrown away. Units u001–u047 run at the chosen M.

## 11. Execution
0. USER SIGNS → build → freeze record (md5s, N1–N7, seed audit). Pace
   probe = u000 at M₀ = 32 → m_select → M → quote, all recorded before
   any gain is read.
1. Preflight + the user's mode → 48 units (resumable; r9_STOP honoured).
2. field_split.py run → P0, Q1/Q2 → reading → results doc and ledger
   row. Promotion is not in scope: this check routes research only.

## Signature
Signed: the user, 2026-12-14 12:16 PST ("sign the field split prereg"),
on the draft as presented:
- the T0 Part A D states;
- the 2×2 of continuation fields F0, F3, F4 and F2 on M worlds with
  common random numbers;
- the gate P0, the primary tests Q1 and Q2 (Holm), readings Z, O, S, OS
  and N, the secondary readouts, and null contracts N1–N7.

M was settled at signature by the user's direction: at least 8, larger
if it buys quality, with time not a constraint. That direction is
written as the variance-based rule in §10, chosen by the probe before
any gain is read. No mode was given; each launch takes the user's mode
at preflight. The freeze record follows as §12.

## 12. Freeze record (2026-12-14 12:55 PST, before any gain is read)
- **Code:**
  - search_eval.cpp f77131c3. It adds `--field-split M` and
    `--fs-seed-offset`, the `AnchorRow` builder, and an input width
    argument for `GuardedNet` (default 882, so the calibration mode is
    unchanged).
  - SearchPlayer.hpp 1efba6f3 (unchanged).
  - Binary build/Release/SearchEval_564e536a.exe.
  - field_split.py b5c192fa; scripts/field_split_run.py e5b59a5e;
    judge_calib.py 33db064b (imported for loaders and clustering).
- **Nets:** as in the calibration check (diag 6971d311, search 3a2abd36,
  equity efdfee07, v6.2 trace 228c8f35, anchor 2e1f46e2).
  - The anchor now also runs batched on CUDA behind the guard at §13
    settings (fallback 1e-2, breach 1e-3, 1,000 verified rows), at width
    238.
- **World seeds:** unit seed + decision index + 800,000,000, i.e.
  1,700,000,000 to about 1,700,388,000. Audited unused in the repo.
- **Smoke test** (u000, M = 2, 3 states; scratchpad, not kept): replay,
  corner and history checks all pass. This file also validated the
  reader.
- **Null contracts** (equity_data/field_split/nulls.json 3d2e0098), all
  PASS:
  - **N1–N4 and N6 on u000** at M = 32 (268 states, 250 in D; u000.fsp
    f1c60fde):
    - the replay equals the calibration .cal bitwise;
    - world 0's F0 and F2 points, and F0's equity, equal the stored P0,
      P2 and E0 bitwise on every legal card;
    - F0 at the played card reproduces the actual score on every state;
    - 50 of 50 states' sampled worlds pass the consistency checks.
    - Guard: diag 2,580,192 rows (7,048 sent to the CPU), screen 606,656
      (1,652), anchor 1,967,488 (9,034). Verified max diff 9.2e-5,
      4.2e-5 and 2.1e-5; 0 argmax mismatches.
  - **N5:** a 20-state repeat of u000 is byte-identical to the probe's
    first 20 records (n5_u000_repeat.fsp 8dd69d28).
  - **N7:** world-0 outcomes differ across legal cards on 59.0% (F3) and
    57.1% (F4) of u000's states. Only this share was read.
- **M rule** (equity_data/field_split/m_select.json 715967ac). It read
  variances only; no mean, sign or z was computed or printed.
  - Fits on u000's 250 D states:

    | contrast | a | b | b/a |
    |---|---|---|---|
    | D_O | 0.616 | 12.98 | 21.1 |
    | D_S | 0.0205 | 1.836 | 89.3 |

  - No grid value reaches SE(M)/SE(∞) ≤ 1.05, so **M = 32** by the
    registered rule.
  - At M = 32, the projected SE ratios are 1.29 (D_O) and 1.95 (D_S).
    Hidden-hand luck dominates the per-state contrasts, the seat
    contrast most of all.
  - Recorded for transparency only, no change here: by the same fit, M =
    64 would give 1.15 and 1.55, and M = 128 would give 1.08 and 1.30.
  - N5b (nested-world truncation) is not needed: the chosen M equals the
    probe's M₀, so u000.fsp is used whole.
- **Pace probe:** u000 alone at M = 32, mode "low priority", **1,343 s**
  (12:28:24–12:50:47).
  - **Quote for u001–u047 at 2-wide: about 12 h, plausible range 9–18 h.**
  - 47 × 1,343 s / 2 = 8.8 h if two units overlap perfectly; 17.5 h if
    the GPU serialises them.
  - The calibration run's 2-wide slowdown (×1.37 per unit, a different
    configuration) gives about 12 h.
  - Low priority with the desktop in use can stretch all of these.
