# League round 14 — lead routing — pre-registration (SIGNED)
# Does v6.2 become a stronger player if a student plays its ordinary leads?

Drafted 2026-12-13. **SIGNED by the user 2026-12-13 15:07 PST** ("sign it and
commit it locally"). Nothing ran before signature. House rules
bind (docs/experiment_rules.md): halt-default, one pre-unblinding
amendment, gate-fires check before any C++ ensemble measurement, ≤2
concurrent SearchEval, resumable drivers, durations from
docs/speed_ledger.md only, preflight + the user's mode before every
launch. Champion of record: **v6.2** (d6990fa1, trace 228c8f35; gate
`moonhead2:0.1:0.17`; nets 8a89da90 / a9653255 / 50492c6d).

## 1. Why this round exists
- **T0 information audit** (docs/information_audit_t0_results.md): the
  search judge finds +0.00384 equity per decision of headroom in the
  champion's ordinary (non-gated) play. **Leads** carry 53% of it on
  27% of decisions; Q♠-in-hand carries 39% on 16%.
- **Information carrier check** (docs/information_carrier_check_
  results.md) read **R1 on leads**. By the same judge:
  - arm b's lead beats the champion's by +0.00198 per decision (SE
    0.00054);
  - arm a's beats it by +0.00153 (SE 0.00062);
  - arm c's does not (−0.00022);
  - b − c = +0.00219 (SE 0.00058), larger at leads than elsewhere
    (bootstrap CI excludes 0).
- R1 routes to a **specialist/router prereg for that domain, judged by
  match play, never by this judge alone**. This is that prereg
  (docs/gated_ensemble_program.md §4.3, the first domain beyond moon
  defense).

**Prior runs checked (2026-12-13).** No routing of leads, and no domain
other than moon-threat states, has been tried. Program §4.1.1 lists
trick index as a hand-rule ingredient of threat gates only. Round 12′
CLOSED "flat-search-as-judge with champion rollouts for router labels /
specialist targets". This round uses the judge for neither: the router
is a fixed hand rule on public state, the specialists are existing
frozen nets, and the claim is match play. The judge's audit only chose
the domain. Round 12′ also found that the judge's opinions and the
DEFENSE objective diverged. Whether its ordinary-play opinions agree
with match play is part of what this round measures.

**Q♠-in-hand is not in this round.** Arm a's test failed there, and
its specificity CI includes 0. It can be its own round if leads pay.

## 2. Candidates (FIXED) and comparator
New gate kind in hearts_net.py, `moonhead2lead:T_lo:T_hi:src`:
- The two-tier moon router behaves exactly as `moonhead2:T_lo:T_hi`.
- On a state where that router does NOT fire, the move goes to the
  **lead net** `src` when the state is a **lead**: play phase (obs 185 =
  0) and nobody has played to the trick (obs 160 = 1). Otherwise the
  champion plays, as in v6.2.
- Gated states (moon router fires) are untouched, leads included.

The lead rule is T0's LEAD bin exactly. On Part A's D states:
- "position in trick = lead" and "table empty" coincide (2,760 /
  2,760);
- the passing flag is never set (0 / 10,234).

On v6-bank passing records obs 160 = 1, which is why the play-phase
conjunct is required.

| candidate | gate | lead net | extra serving cost |
|---|---|---|---|
| **LA** | `moonhead2lead:0.1:0.17:a` | arm a a9653255 (already the tier-1 net and router) | none: arm a's logits are already computed every decision by the fused moonhead2 path |
| **LB** | `moonhead2lead:0.1:0.17:b` | arm b 8b1d1551 (v6 Stage-3, HeartsNetV6 d320) | one 7.44M forward on ordinary leads |

**Comparator everywhere: v6.2** (d6990fa1 / 228c8f35). A candidate and
v6.2 differ only on ordinary leads where the lead net's argmax differs
from the champion's. That is about 45% of ordinary leads by the carrier
check's agreement rates, roughly 10–12% of play decisions. This is ten
times E50's exposure (~1%). No other candidate, threshold or lead net
is added after data.

## 3. Instruments and null contracts (all before any outcome)
Assembler scripts/assemble_r14_candidate.py (on the r11 assembler's
pattern) builds each candidate as one 882-input module plus trace. The
assembler asserts component md5s and the following contracts:
1. **Equivalence** on 4,096 real obs-v2 holdout rows (the r11
   validation set convention):
   - candidate ≡ v6.2 bitwise on every row that is gated, non-lead or
     passing;
   - on non-gated lead rows the candidate's logits ≡ the lead net's;
   - with the lead rule disabled the candidate ≡ v6.2 bitwise
     everywhere.
2. **Lead rule** reproduces T0's LEAD membership on Part A's 10,234 D
   states (2,760 exactly) and fires on 0 v6-bank passing records.
3. **Trace ≡ eager** on the same rows; the trace rejects 556-dim input.
4. **Components** tensor-equal to 8a89da90 / a9653255 / 50492c6d (and
   8b1d1551 for LB).
5. **Gate fires (C++ side):** before the first measurement of each
   candidate, its output for one match/deal on a fixed seed differs
   from v6.2's on the same seed.
6. **Strength instrument A/A:** the same seed twice gives identical
   per-deal diffs (r11's convention).

## 4. Stage 1 — screen and mechanical selection (estimation, not a claim)
- **Strength:** paired neutral-raw vs v6.2 (neutral_raw_eval.py
  `--seed --shards --diffs-out`), **n = 10,000 deals per candidate** as
  two 5,000-deal units.
  - Unit seeds 1,300,000,000 and 1,400,000,000 (shards at +w·1e6),
    audited unused at freeze.
  - Both candidates play the same deals, so the paired LB − LA
    difference is also available.
  - Reported: Δ/deal vs v6.2 with SE.
- **Defense retained:** vectorized clone defense probe, 1,000
  CRN-paired matches vs `shooter_sel_v2` and held-out `shooter_sel_v1`.
  Seed block 760,000,000, as in r11/r12′, run for LA, LB and v6.2.
  Reported: Δ moons/match vs v6.2.

**Eligibility** (both required):
- **S:** Δ/deal vs v6.2 < 0 at one-sided p < 0.05 (z ≤ −1.645, n =
  10,000).
- **D:** Δ moons/match vs v6.2 ≤ +0.10 against both clone attackers.
  Leads are not where defense lives, but routing a quarter of ordinary
  decisions could reopen moons before the router fires. +0.10 is about
  3 probe SEs and under half of v6.2's gain over v6.1.

**Selection:**
- Both eligible → **LB only if LB beats LA on the paired screen
  (LB − LA < 0, one-sided p < 0.05)**; otherwise LA, which costs
  nothing to serve.
- One eligible → that one.
- **None eligible → the round closes with the screen table as its
  result; no battery.**

Exactly one candidate goes to the battery.

## 5. Battery on the selected candidate (conjunctive, halt-default, raw-only promotion)
### 5.1 Match gate vs v6.2: strength
scripts/run_match_gate.py, mixed anchors, n = 6,400, 128 chunks × 50
(`--procs 8`). ONE fresh explicit seed is fixed in
equity_data/r14/ni_seed.txt before launch. No interim look.
- **Primary (superiority):** Δplacement < 0, one-sided α = 0.05.
- **Co-primary (non-inferiority):** win-rate LB95(Δwin) ≥ −0.025
  (discordant-count formula, as r10/r11/r13).
- Secondary: Δscore/match. NI's placement bar (UB95 ≤ +0.030) is
  implied by a superiority pass and reported.
- Power, stated in advance:
  - r11/r13 calibration: about 0.18–0.22 placement per point/deal.
  - Placement SE at n = 6,400: 0.0032–0.0034 when ~1% of decisions
    differ; it will be larger here.
  - At SE 0.004 the gate detects −0.012 placement (≈ −0.06/deal) about
    nine times in ten, and −0.006 (≈ −0.03/deal) a bit under half the
    time.
  - The screen's S bar (≈ −0.033/deal at SE 0.020) sits near the
    lower edge of that range. A candidate that barely clears the
    screen is a coin flip here.

### 5.2 Defense non-inferiority vs the search attacker
The SEL defense gate, one match per process (scripts/run_r13_gate.sh
convention, 2-wide). The candidate plays the **512 matches on which
v6.2's rows already exist**: r13's E50 rows on r11 shards 4..11
(gate_e50) and on fresh shards 850,000,000 + j·1e6 (ext_e50).
- Test: paired candidate − v6.2 moons conceded/match, n = 512,
  **UB95 ≤ +0.15** (one-sided α = 0.05).
- At r13's paired SE (0.052) a true 0 passes with UB ≈ +0.086.
- +0.15 gives back about half of v6.2's −0.266 over v6.1.
- Gate-fires (§3.5) runs first.

### 5.3 Guard
Substrate unchanged (search 3a2abd36, equity efdfee07,
hearts_web_model.pth 8a89da90, Hall_of_Fame champion files); candidate
component state dicts tensor-equal to their sources; gate string as
registered.

### 5.4 Order and halts
1. Build and null contracts.
2. Stage 1 screen, then selection. [No eligible candidate: CLOSE.]
3. Gate-fires, then the match gate. [Superiority or win co-primary
   fails: HALT, no promotion; 5.2 is not run.]
4. Defense NI. [Fail: HALT, no promotion.]
5. Guard → results doc before narrative → **promotion only on the
   user's word.**

## 6. What results are allowed to mean
- **All pass:** handing ordinary leads to the selected student makes
  v6.2 a stronger match player against mixed anchors, without giving
  back the moon defense. The judge's lead headroom (T0) is real in
  match play. The selected module replaces v6.2.
- **Screen closes the round (no S):**
  - the judge's lead preference does not show up as deal points at
    this precision;
  - for both students, their weakness in what follows a lead (or the
    judge's partiality to its own family) outweighs the lead gain;
  - leads stay with the champion. The next step is the user's choice:
    Q♠-in-hand routing, a lead specialist trained for the role (program
    §4.2.2 with the default frozen), or the O2 branch.
- **Superiority fails, win NI passes:** no measurable match gain; no
  promotion (a change with no measured gain and added serving
  complexity is not promoted).
- **Defense NI fails:** routing leads costs moon defense; recorded; no
  promotion.
- No claim about the information route as such (the carrier check's
  b − c confound stands). No claim about human opponents. One draw per
  student recipe.

## 7. Threats to validity
- **Judge partiality.** The domain and both lead nets were chosen
  through a judge from the champion's own distillation family. That is
  why the claim is match play.
- **Exposure.** About ten times any previous routing change. The
  students are 0.6–0.8 points/deal weaker as whole nets (Stage-3
  screens). Leads set up the next three plays the champion makes, so
  composition effects are the main risk. Only match play prices them.
- **Seen selection.** The carrier-check numbers that picked leads and
  these two nets are seen. The screen and battery seeds are fresh.
- **Screen field ≠ NI field** (3 × v3-m7 vs mixed anchors). The screen
  selects; NI decides.
- **Defense pairing reuses r13's rows.** The comparator rows are
  E50 = v6.2 on the same engine path. The engine binary must reproduce
  one r13 row bitwise (as r13's gate-fires did); otherwise both modules
  rerun on the fresh shards.
- **Serving.** The new gate fires WITHOUT an opponent moon-alive. The
  site's champion short-circuit (moon-alive pre-filter) would skip it.
  A promoted lead-routing module needs a perilune-site code change
  before serving, beyond weights and MODEL_MD5_EXPECT.

## 8. Cost (ledger rows)
- Build + null contracts: minutes.
- Screen strength: 4 units × 5,000 deals; r12′'s three-net unit at 8
  workers took 29 m, r11's ~42 m with other load. About 2–3 h, plus
  one ledger row for the fourth net in LB.
- Clone probes: r12′ took 261 s per attacker for 3 modules + base, so
  about 10 min.
- Match gate n = 6,400: 6 h 01 m (r11 at headroom 0.25; r13 at full
  speed).
- Defense NI: 512 units; r13 took 8 h 42 m for 320 at 2-wide, so about
  14 h.
- **Total if everything runs: about 23 h.** About 3 h if the screen
  closes the round.

## 9. Execution
0. USER SIGNS → freeze record: code md5s (hearts_net.py, assembler,
   drivers), seed audit, null contracts.
1. Preflight + mode → screen → selection (results table before any
   battery).
2. Preflight + mode → gate-fires → match gate → verdict; halt-default.
3. Preflight + mode → defense NI → verdict.
4. Guard → results doc → promotion only on the user's word.

## Signature
Signed: the user, 2026-12-13 15:07 PST ("sign it and commit it locally"), on
the draft as presented: two candidates (LA, LB), the stage-1 screen
with eligibility S and D, the superiority match gate, the defense NI
on the 512 existing v6.2 rows (UB95 ≤ +0.15) and the guard. No mode
was given at signature; each launch takes the user's mode at preflight.
Freeze record follows as §10 before any outcome is measured.

## 10. Freeze record (2026-12-13 15:22 PST, before any outcome is read)
- **Code:** hearts_net.py 0ad5f6ec. It adds gate kind
  `moonhead2lead:T_lo:T_hi:src`, a `lead` net slot (`lead_sd` in
  save_hybrid / net_from_checkpoint) and `HeartsHybrid.lead_rule`.
  Existing gate kinds are untouched.

  Other code: assemble_r14_candidate.py ab81d670; scripts/r14_stage1.py
  499d0461 (accepts mode "low priority" = BelowNormal, no pacing);
  neutral_raw_eval.py d8b65c9b; orchestrator.py 26df3065;
  defense_probe_vec.py 69e07543; match_eval.py c0b264aa.

  Attackers: shooter_sel_v2 0c0a26b1, shooter_sel_v1 f5707496.
- **Candidates:**

  | candidate | checkpoint | trace | gate |
  |---|---|---|---|
  | LA | equity_data/r14/r14_LA_ensemble.pth fc04eddc | 211daf92 | `moonhead2lead:0.1:0.17:a` |
  | LB | r14_LB_ensemble.pth a10fbb2d | 1c7f4ce7 | `moonhead2lead:0.1:0.17:b` |

  Comparator: v6.2 d6990fa1 (equity_data/exploiter_r11/
  r11_E50_ensemble.pth).
- **Null contracts** (equity_data/r14/validate.log, assemble.log), all
  PASS:
  1. On the first 4,096 holdout rows (630 passing, 457 gated, 819
     leads, 806 routed), for both LA and LB:
     - the candidate is bitwise equal to v6.2 off the routed rows;
     - it is bitwise equal to the lead net (arm a's forward for LA,
       arm b's for LB) on the routed rows;
     - with the lead rule disabled it is bitwise equal to v6.2
       everywhere;
     - its argmax differs from v6.2's on 281 rows (LA) and 286 rows
       (LB), so the check is non-vacuous.
  2. The lead rule fires on 2,760 of Part A's 10,234 D states, equal
     to T0's LEAD state by state. It fires on 0 of 12,282 holdout
     passing records.
  3. Trace ≡ eager on 512 rows; both traces reject 556-dim input.
  4. Components are tensor-equal to their sources: champion 8a89da90
     (91 tensors), router a9653255 (120), specialist 50492c6d (120);
     for LB also lead 8b1d1551 (96). LA has no lead slot.
  5. Gate fires, Python side, for the screen: on throwaway seed
     5,560,000 (200 deals, 4 shards), LA's per-deal diffs vs v6.2 are
     non-zero on 74 of 200 deals. The C++-side gate-fires check runs
     before §5.2, as registered.
  6. Strength A/A: the same run twice gives identical per-deal diffs.
     Its mean was not read.
- **Seed audit:** no prior use in docs/, scripts/, root *.py, cloud/ or
  equity_data/verdicts/ of 1,300,000,000 + w·1e6, 1,400,000,000 + w·1e6
  or 5,560,000. The 760,000,000 probe block is reused deliberately, as
  in r11/r12′.
- **Screen run:** scripts/r14_stage1.py, mode "low priority", 8 workers,
  10 shards × 500 deals per 5,000-deal unit. Verdict:
  equity_data/verdicts/r14_stage1_screen.json.
