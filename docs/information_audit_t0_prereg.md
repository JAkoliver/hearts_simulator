# Information audit T0 — pre-registration
# Where does the raw champion lose value in ordinary play, and does it already know what it would need?

Drafted 2026-12-12. **SIGNED by the user 2026-12-12 14:22 PST** ("yes,
sign it"), O3 threshold 0.001 equity per decision. Nothing ran before
signature. House rules bind
(docs/experiment_rules.md): halt-default, one pre-unblinding amendment,
durations from docs/speed_ledger.md only, resumable drivers, ≤2
concurrent SearchEval, preflight + the user's mode before every launch.
Origin: docs/v6_postmortem.md §7.3 (T0, designed 2026-08-16) and §7.5
(v6(2) needs T0/T1 evidence or a new signal source). Champion of record:
v6.2 (d6990fa1), whose default net 8a89da90 plays ~95% of decisions.

**Prior T0 (round 5, 2026-08-17).** The postmortem's T0 probes already
ran once, on threat features only: docs/exploiter_league_r5_prereg.md
§3.1, equity_data/verdicts/r5_t0_info_audit.json (linear probes on the
v6 bank holdout, split by match). Per-seat deal points R² 0.62 from the
global token (raw input 0.39); moon-alive AUC 0.975 given points taken
(raw 0.911); Q♠ holder accuracy 0.93 (raw 0.84); per-card taken-by from
the card token 0.784, equal to the raw channels' 0.787 (capture
attribution absent). Its search-vs-raw section reported only
disagreement RATES against the teacher's argmax (all play 0.447), which
measure difference, not loss. This audit adds what round 5 did not
have: (i) a judged LOSS map over ordinary play (Part A), and (ii)
ordinary-play features plus a nonlinear probe column (Part B), with
round 5's three threat features re-fitted under this spec as a
replication.

## 1. Why this audit exists
All three ensemble promotions (v6, v6.1, v6.2) changed moon defense
only; every one passed non-inferiority with ordinary play
"statistically indistinguishable". The net that plays ordinary Hearts is
still July's 8a89da90. The closed routes (scale without data, from-
scratch distills, same-lineage distillation, PPO in the champion's
config regime) and round 5 constrain how ordinary play can improve:
**the champion cannot be given new inputs additively.** Zero-initialised
adapters trained by anchored PPO never became a used pathway, and
warm-started adapters disturbed the trunk at every dose (r5 results,
Addendum W; gated_ensemble_program.md §1). Two delivery routes remain
open: (a) the gated-ensemble DOMAIN route (program §4.3: a specialist
that has the information plays a recognisable domain; a router hands it
those states), and (b) adapters trained JOINTLY with an anchored trunk
fine-tune (recorded untested in r5). Before paying for either, this
audit answers two questions with no network trained to play:
- **Part A (loss map):** on which kinds of ordinary-play decisions does
  the champion's move lose value according to the search judge, and how
  much in total?
- **Part B (decodability):** which candidate features can the champion
  already read off its own hidden state, and which are missing?

Part C joins them into a routing decision for the next training round.
No candidate, no gate, no promotion in this audit.

## 2. Frozen objects
- **Audited policy:** 8a89da90 (Hall_of_Fame/hearts_model_milestone_
  1785322724.pth), the default component of v6.2 and v6.1.
- **State source (Part A):** natural self-play, four seats of the v6.1
  diagnostic trace 6971d311 (round 12′ instrument; emits the gate flags
  and the champion's argmax per decision). v6.2 differs from v6.1 only on
  states with 0.17 < p ≤ 0.26, which are gated states and outside Part A's
  headline population (§3.1); the distribution shift this leaves is
  disclosed, not corrected. No shooter clones at the table.
- **Judge:** the served match-aware flat searcher, search trace 3a2abd36
  + equity model efdfee07, **K = 256** (round 12′ amendment; preference
  self-agreement 0.945 at K = 256, stage 0).
- **Instrument:** SearchEval 9039ee9c's `--threat-bank` mode plus ONE
  new selection option (§3.2); the rebuilt binary's md5 is recorded at
  freeze. Reader: threat_bank.py.
- **Probe data (Part B):** the v6 Stage-2 bank expert_data/v6_bank
  (1.52M records, obs 882 + belief labels), split BY MATCH with
  v6_distill.load_bank's rule (holdout_mod 20) — rule 4.

## 3. Part A — the loss map

### 3.1 Population
Every non-passing decision with ≥ 2 legal actions in the self-play
above. Two strata, fixed by the trace's own gate flag:
- **D (default-net states, the headline):** the gate does not fire.
- **G (gated states):** reported separately and never pooled into a D
  figure. Round 12′ already measured G, and found the judge blind to a
  deliberate shooter there.

Passing is excluded throughout. Round 12 showed this judge's pass
preferences are worse than the champion's raw pass.

### 3.2 Instrument change and null contracts
New option `--bank-select {gated,all}` (default `gated` = round 12′
behaviour). `all` admits every population state, sampled every N-th
(N fixed at freeze from a pace probe so that **10,000 D states** are
judged). Each record keeps round 12′'s layout, including gate_lo /
gate_hi for stratum assignment and act_champ. Null contracts, all
before any audited row:
1. `gated` mode on the new binary reproduces one round-12′ bank unit's
   records bitwise.
2. In `all` mode, the records for G states of one match equal `gated`
   mode's records for the same match and seeds. Selection does not
   change judging.
3. act_champ equals the Python 8a89da90 argmax on the same observation
   for 200 sampled states.

### 3.3 Quantities
Each state is judged twice with independent search seeds (A and B).
Q_s(a) is the judge's equity for action a under seed s (round 12′
units).
- **Cross-fitted loss** L = Q_B(argmax Q_A) − Q_B(champ), averaged with
  the swapped version (A↔B). Choosing the best move on one seed and
  valuing it on the other removes the winner's curse that a same-seed
  estimate has.
- **Headline H:** mean L over D states, SE clustered by match.
- **Confirmed-loss state:** the champion's move is below seed A's best
  by > 2 SE in A, and below seed B's value of that best move in B. The
  rate is reported.
- The argmax disagreement rate, reported alongside, for comparison with
  the teacher-match figures in the postmortem (F7).

### 3.4 Bins (registered axes; each axis partitions D)
| axis | values |
|---|---|
| trick number | 1 / 2–4 / 5–8 / 9–13 |
| position in trick | lead / 2nd / 3rd / 4th |
| following vs discarding | follows suit / void (discard) |
| Q♠ status | in own hand / unseen / played or captured |
| points in current trick | 0 / > 0 |
| hearts broken | no / yes |
| opponent moon-alive (gate off) | none / at least one |
| match stage (highest total) | < 50 / 50–79 / ≥ 80 |
| legal moves | 2 / 3–4 / ≥ 5 |

Per bin: share of D decisions, share of total D loss, mean L (SE),
confirmed-loss rate. **Concentration** = loss share ÷ decision share.

## 4. Part B — decodability probes
Frozen 8a89da90, forward only. Representation: the trunk output after
final_norm, which is the global token (value side) and the 52 per-card
tokens (policy/belief side). Probes are fitted on a 200,000-record
by-match train subsample and scored on ≥ 50,000 holdout records.
- **Primary:** linear probe (ridge or logistic) on the matching token(s).
- **Secondary:** a one-hidden-layer MLP (width 256) on the same tokens.
  It reads "decodable but not linearly"; it never overrides the
  primary's band.
- **Input baseline:** the same linear probe on the raw 556-dim input,
  to separate "the net computes it" from "it is linearly in the input".

| # | feature (ground truth) | metric |
|---|---|---|
| B1 | points each opponent has taken this deal, relative seats (obs-v2 ext) | R² |
| B2 | each opponent void in each suit, relative seats | AUC |
| B3 | moon-alive per opponent, relative seats | AUC |
| B4 | Q♠ status: unseen / captured by relative seat 0–3 | accuracy |
| B5 | current trick: winning seat so far (relative), points on the table | accuracy / R² |
| B6 | points left in the deal, tricks left | R² |

**Bands (holdout, primary probe):**
- **decoded:** AUC/accuracy ≥ 0.95 or R² ≥ 0.90
- **absent:** AUC/accuracy ≤ 0.80 or R² ≤ 0.60
- **partial:** anything in between

B1–B3 cover the postmortem's item 1 (relative-frame attribution) and
item 3 (capture attribution, moon-alive, Q♠). B1, B3 and B4 replicate
round 5's probes under this spec (round 5: R² 0.62, AUC 0.975
conditional, accuracy 0.93 on a 5-way holder label); both are reported
side by side, and a disagreement in band between them is reported, not
resolved. B2, B5, B6 and the whole MLP column are new.

## 5. Part C — the reading (registered before data)
- **Hot bin:** concentration ≥ 1.5, at least 10% of total D loss, and
  bin loss > 2 SE above zero.
- **Registered links** between bins and features:
  - Q♠ status ↔ B4
  - discarding ↔ B2
  - opponent moon-alive (gate off) ↔ B3
  - points in trick / position ↔ B5
  - tricks 9–13 ↔ B6
  - points taken ↔ B1 (via the points-in-trick and match-stage axes)

  Match stage has no probe, because match context is already an input.

Outcomes:
- **O1 — information candidate:** a hot bin whose linked feature is
  absent or partial. The bin becomes a candidate DOMAIN for the
  gated-ensemble route (program §4.3), ranked by its loss share: next is
  a T1-style check under its own prereg (does an existing obs-v2 student
  that carries the feature, arm a or arm b, beat the champion on that
  bin by the same judge?), then a specialist ladder and a router. The
  joint adapter + anchored trunk fine-tune route is the alternative the
  user may pick instead. Additive adapters on 8a89da90 alone are closed
  (§1) and are not an O1 option.
- **O2 — lookahead, not information:** every hot bin is linked to a
  decoded feature. The loss is the judge's lookahead, which new inputs
  to a raw net are unlikely to recover. No information route is
  justified from T0; next is T1 (the perfect-information ceiling) or a
  new signal source.
- **O3 — flat:** no hot bin, or H's upper 95% bound below **0.001
  equity per decision** (set at signature; for scale, under a fifth of
  round 12′'s +0.0052 per gated state, below). The judge sees little
  ordinary-play headroom for the raw net. The next round targets
  attacker diversity and cross-deal memory (§6), not ordinary-play
  information.

For scale only, not a bar: round 12′ measured the searcher's own argmax
at +0.0052 equity per GATED state over the champion's.

## 6. What this audit cannot say
- **Cross-deal opponent memory** (postmortem §7.2 item 2) cannot be
  valued here: the judge itself sees only the current deal and match
  totals. Its case rests on the external moon check, run separately,
  and on attacker telemetry.
- The judge is a flat searcher with champion rollouts. Its Q values are
  its opinion, known to be wrong on passes (round 12) and blind to a
  deliberate shooter (round 12′). It is also the oracle whose search beat
  raw play and from which the champion's lineage was distilled; L is
  headroom by THIS judge, not a strength claim.
- Bins are reported margin by margin; axes are correlated, and nothing
  here is causal.
- Linear probes can understate what a net uses; the MLP column is
  reported for that reason. Probe states come from the teacher bank, not
  the champion's self-play.
- K = 256 noise: the cross-fit removes selection bias, not variance; SEs
  carry it.

## 7. Cost (ledger basis; re-quoted from a pace probe before launch)
- **Part A:** the ledger row for round 12′'s bank (2026-10-03,
  SearchEval --threat-bank K = 256, 2-wide, full speed) is ~1.75 s per
  judged state per seed, on GATED states. 10,000 states × 2 seeds is
  therefore of order 10 hours at that rate. Ordinary states may cost
  differently, so the pace probe sets the quote. The binary rebuild uses
  the existing build scripts.
- **Part B:** no ledger row exists (champion forward passes + linear
  fits). It is measured on a pilot before any duration is quoted.

## 8. Execution
0. USER SIGNS → freeze record: binary md5, N,
   seed block audited unused, sample sizes.
1. Build `--bank-select` → null contracts 1–3 → pace probe → quote.
2. Part A run (resumable, stop-file aware) → readout.
3. Part B probes (can run alongside step 2; CPU/GPU light) → readout.
4. Part C reading → results doc before narrative → the user picks the
   next round's prereg.

Signature: the user, 2026-12-12 14:22 PST ("yes, sign it and commit both
locally"), on the revision that records round 5's prior T0 probes and
routes O1 to the gated-ensemble domain route. Freeze record (binary md5,
N, audited seed block, sample sizes) is appended at §8 step 1, before
any audited row.

## 9. Freeze record — Part A instrument (2026-12-12 14:45 PST, before any audited row)
- **Binary:** SearchEval md5 **21de1c85**, built from search_eval.cpp md5
  7e58e774. The round-12′ binary 9039ee9c is kept beside it as
  build/Release/SearchEval_9039ee9c.exe. Judge unchanged: search trace
  3a2abd36 + equity efdfee07, K = 256; state source the v6.1 diagnostic
  trace 6971d311; no clone at the table (no `--attacker-model`).
- **Implementation details of §3.2, fixed before data (disclosed; none
  changes a registered quantity):**
  1. `all` mode keys each judge seed on the DECISION index (every
     eligible decision, judged or not): seed = unit seed + decision·64 +
     k·8 + s. Selection therefore cannot change judging, which is what
     null contract 2 tests. This needed a second flag,
     `--bank-seed-key {state,decision}` (default `state` = round 12′);
     `all` requires `decision`. §2's "ONE new selection option" is thus
     two flags; the round-12′ configuration is untouched (contract 1).
  2. "Sampled every N-th" is implemented as a hash draw at rate 1/N
     (splitmix64 of unit seed and decision index), so selection cannot
     alias with the 4-seat / 13-trick periodicity of the decision stream.
  3. The "following vs discarding" axis does not apply to leads; leads
     form a third value "lead (n/a)" on that axis and are reported, not
     dropped, so the axis still partitions D.
  4. Seed A = s 0, seed B = s 1 of the same state. The confirmed-loss
     rule is applied in the A→B direction as worded in §3.3.
- **Null contracts (all PASS, 2026-12-12; equity_data/t0_audit/nulls/):**
  (1) `gated` mode on 21de1c85 reproduces round-12′ unit u000 (seed
  800,000,000, clone in odd matches, K 256) **bitwise, 1,348,016 B**;
  (2) one match at seed 897,000,000, K 16 × 2 seeds, decision-keyed: all
  50 `gated` records equal their `all`-mode records in every field but
  the per-file state counter (all-mode file: 918 records, 459 eligible
  decisions, gate on 25); (3) on 200 states of that all-mode file the
  recorded act_champ equals the Python 8a89da90 argmax, and gate_lo /
  gate_hi equal the v6.1 Python ensemble's, with 0 mismatches.
- **Pace probe** (scripts/run_t0_audit.sh probe; throwaway seeds
  898,000,000 + u·8,000; K 256 × 2 seeds; 15 states per unit; each unit
  beside null contract 1, i.e. two SearchEval processes): 102 s and 82 s
  per 15 states including model load = **6.1 s per judged state per
  process**, ≈ 3.1 s per state at 2-wide.
- **Part A layout:** units of 8 matches at seed **900,000,000 + u·8,000**,
  **N = 16** (judge each eligible decision with probability 1/16),
  **48 units** (384 matches; at ~460 eligible decisions per match and
  ~95% D, an expected ~10,500 D states). ≤ 2 concurrent, stop file
  r9_STOP, resumable per unit. **Extension rule (outcome-blind):** if the
  48 units hold fewer than 10,000 D states, units u048, u049, … are
  added in order until they do; the readout uses every completed unit.
- **Quote:** ~11,000 judged states × 3.1 s at 2-wide ≈ **9.5 h** (model
  load amortises over ~230 states per unit, so this is an upper-side
  figure).
- **Analyzer:** t0_audit.py md5 ada3b838 (Part A readout, §3.3–3.4 and
  the §5 O3 rule), reader threat_bank.py 1be7c7d9, driver
  scripts/run_t0_audit.sh a63c35ab, contracts scripts/t0_audit_nulls.sh
  3b9178b4. The analyzer was dry-run on contract 2's K 16 file only.
- **Seed audit:** 897M, 898M and 900,000,000–900,384,000 appear nowhere
  in the repository's docs, scripts or code before this record; 897M and
  898M are now spent (contracts, probe); 900M is reserved for Part A.
- Part B (probes) has no freeze yet: its pilot and freeze come before
  any probe is scored.

## 10. Freeze record — Part B probes (2026-12-13 10:15 PST, before any probe is scored)
- **Script:** t0_probes.py md5 **11cd494d**; champion
  Hall_of_Fame/hearts_model_milestone_1785322724.pth, md5 8a89da90
  (asserted at start). Output: equity_data/t0_audit/partB_readout.json.
  Runs at BelowNormal priority.
- **Data:** the v6 bank, PLAY records only (the six features are
  trick-play quantities; pass records are excluded): 2,304 matches,
  1,291,433 play records. **Holdout** = the bank's own rule,
  md5(file:match) % 20 == 0: 123 matches, **67,938 records**, all
  scored (the same rows as round 5's holdout play records). **Train** =
  non-holdout matches in a seeded shuffle (seed 20,261,213, used nowhere
  else in the repository), whole matches until ≥ 200,000 records: 359
  matches, 200,109 records, cut to exactly **200,000** (tail of the last
  match dropped). No train/holdout overlap (asserted).
- **Token:** all six features are deal-level, none per-card, so the
  "matching token" is the **global token** after final_norm (320-d) for
  every feature.
- **Implementation details fixed here (§4 left them open):**
  1. B1 and B3 targets are the 3 opponents (relative seats 1–3), as
     §4's table says. Round 5's 4-seat forms (and its moon-alive AUC
     conditional on points taken) are reported side by side, never
     banded.
  2. **B2 = REVEALED void** (an opponent failed to follow the suit):
     public information. The v1 input already carries it (obs 165–180)
     in ABSOLUTE seats; the target is the relative-frame version, which
     makes B2 the same kind of test as B1/B3 (§4: "relative-frame
     attribution"). Relative seat k = absolute (seat + k) mod 4. Void
     from the TRUE hidden hands is a belief quantity, not information
     the input could carry, and with an unknowable part its AUC ceiling
     sits below the bands; it is reported as a side figure, never
     banded.
  3. B4 is round 5's 5-way label (unseen, which includes "in own hand",
     / captured by relative seat 0–3).
  4. B5 = winning seat so far (3-way, relative seats 1–3, states with
     at least one card on the table) and points on the table (R², all
     states). B6 = points left (26 − points captured) and tricks left.
     A feature made of two quantities (B5, B6) takes the **weaker**
     quantity's band. Within one quantity, per-seat / per-suit outputs
     are averaged (round 5's convention).
  5. Probes (no tuning; the holdout is scored once): primary linear =
     round 5's code (closed-form ridge λ = 1 for R²; full-batch L-BFGS
     logistic/softmax, 200 iterations, L2 1e-4, standardized inputs).
     MLP = 256 hidden ReLU, Adam 1e-3, weight decay 1e-4, batch 1,024,
     15 epochs, seed 0, standardized inputs and regression targets.
     Input baseline = the linear probe on the raw 556.
  6. **Part C is applied mechanically** from the Part A readout
     (equity_data/t0_audit/partA_readout.json, md5 a7eda20c), with §5's
     links as a table: Q♠ status → B4; following vs discarding → B2;
     moon-alive → B3; points in current trick → B5 and B1; position in
     trick → B5; trick number 9–13 → B6; match stage → B1; hearts broken
     and legal moves → none. Outcome O3 if Part A is flat (it is not);
     O1 if any hot bin's linked feature is not decoded; O2 if all are
     decoded; a hot bin with no linked feature is reported as
     unresolved. Part A's hot bins: position = lead (→ B5); following
     vs discarding = lead (n/a), the same 2,760 states (→ B2 by the
     axis link); Q♠ in own hand (→ B4).
- **Noted before scoring, so it cannot be read as post hoc:** at the
  hot bins' own states, the linked features carry little: when Q♠ is
  in one's own hand its location is in the input; at a lead the current
  trick is empty; discarding does not apply to a lead. The mechanical
  reading follows the registered links anyway, and this note is
  reported next to it, not used to override it.
- **Outcome-blind checks:** (a) seat frame: relative points from the
  taken-by planes equal the absolute round scores rotated by the
  record's seat on 20,000 of 20,000 rows; (b) the 2,961 revealed voids
  in those rows never contradict the true hands (0 cases), which also
  confirms the label order is relative seats 1–3; (c) trick
  reconstruction for B5: 0 inconsistent rows.
- **Pilot:** two timing-only runs on train-pool matches only (20,215
  fit / 5,031 scored, never the holdout; scores computed but neither
  stored nor printed): 43 s, then 48 s after item 2's B2 definition was
  fixed. **Quote:** ~10× the pilot's training size, so ≈ 8–10 min.
