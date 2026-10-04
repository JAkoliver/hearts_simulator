# Round 12′ — threat-state search bank: pre-registration (SIGNED)
# Search-judged routing and search-distilled defense for the v6.1 ensemble

Drafted 2026-09-26. Nothing runs before signature. House rules bind
(docs/experiment_rules.md): halt-default at every stage, one
pre-unblinding amendment per stage, seeds/bars fixed here, durations
from registered pace probes, gate-fires check before any C++ ensemble
measurement, preflight + the user's mode before every launch (r9 §9 ops
contract). Champion of record: v6.1 = 710c2102 (trace 85ee0851;
default 8a89da90, tier-1 = router = arm a a9653255 at p > 0.10, tier-2 =
B1 50492c6d at p > 0.26). Provenance: docs/gated_ensemble_program.md
§4.1.4/§4.2.3/§7.9; docs/exploiter_league_r11_results.md;
docs/passing_audit_r12_results.md.

## 1. Why this round, and the two lessons it is built on

The ensemble's defense has been improved twice (r7: a stronger net in
threat states; r11: confining a trained specialist to the states where
its cost is low). Both levers are now near their limit: the router is a
confidence threshold on a moon head, not a judgment of whether handing
off pays HERE, and the specialist's only trained signal (the r9 deal-
level moon penalty) buys defense with ordinary-play cost. The program
doc's next mechanism (§4.1.4) is different in kind: use SEARCH AS A
JUDGE of fixed policies on threat states — for each gated state, the
searcher rates every legal action, so we learn (a) whether the
specialist's action is actually better than the champion's there (a
router label) and (b) what the best action is (a distillation target).

Two lessons are registered into the design:
- **Measure the oracle before using it (round 12).** Flat search at 24
  determinizations was a noisier passer than the net it was meant to
  teach. This round's stage 0 measures the searcher's self-agreement on
  threat states at several K and REFUSES to build a bank from an oracle
  that does not agree with itself.
- **Do not train the specialist by PPO against an outcome signal
  (rounds 8–9).** The specialist product here is imitation of search
  action values on gated states only — the r2 recipe that failed as a
  WHOLE-net candidate under drift constraints, now confined by the
  router to ~5% of decisions, which was the program's stated reason to
  revisit it (§4.2.3).

## 2. Products (built from ONE bank), candidates and the comparator

Bank record (per gated decision, §3.2): obs v2 (882), legal mask, the
tiers that fired (p > 0.10 / p > 0.26), the actions of the champion,
arm a and B1 on that state, the searcher's per-action mean value and SE
(match equity, the served objective), the searcher's argmax, seat,
match/deal context, source (self-play / clone-shooter match), seed.

- **P1 — search-judged router**: a small classifier (input: the 882
  obs; architecture: the equity model's MLP shape, or the champion's
  global token + arm a's aux outputs — fixed at freeze) predicting
  "the searcher rates the SPECIALIST's action above the champion's by
  more than 1 SE" on gated states. Deployed as the gate of the
  ensemble in place of the confidence threshold: fires when the
  classifier's probability > θ (θ fixed by the exposure census exactly
  as in r11: three arms at 75/50/25% of the current gated volume).
- **P2 — search-distilled specialist**: a 19.37M obs-v2 net initialised
  from B1 (50492c6d), trained by imitation on the bank's gated states
  only, soft targets = softmax(values / τ_t) with τ_t = 1 point of
  equity (v6_distill.py recipe; value/belief heads frozen), holdout by
  seed block. Selection of the epoch on the cheap loop (§4).
- **Candidate cells** (each an 882 module; three frozen or distilled
  nets; served cost as v6.1):
  - A: learned router (P1) + B1 specialist;
  - B: v6.1's two-tier router + P2 specialist;
  - C: learned router (P1) + P2 specialist.
- **Comparator everywhere = v6.1** (710c2102 / 85ee0851). No training
  of the default net; the search substrate is untouched.

## 3. Stage 0 — oracle calibration (go/no-go; ~1 night)

### 3.1 States
500 gated states of v6.1 (tier-1 fires) drawn from 60 v6.1 self-play
matches and 60 clone-shooter matches (sel v2 0c0a26b1 in one seat),
seed block 799,000,000 + m·1,000 [audited at freeze], recorded WITH the
engine state so the searcher can be run on them repeatedly.
### 3.2 Oracle
The served match-aware flat searcher (556 trace 3a2abd36 + equity
efdfee07, full rollouts, belief-weighted determinizations), run on each
state at **K ∈ {64, 256, 1024}** with two independent seeds each.
### 3.3 Registered quantities (per K)
- argmax self-agreement across seeds;
- **preference self-agreement**: sign(v[spec] − v[champ]) equal across
  seeds on states where both actions are legal and differ, restricted
  to states where |v[spec] − v[champ]| > 1 SE in at least one seed;
- the gap's noise: mean SE of (v[spec] − v[champ]) at that K;
- the fraction of states where champion, arm a and B1 all agree (no
  routing question exists there — they are dropped from P1's training).
### 3.4 Go/no-go (mechanical)
K* = the smallest K whose preference self-agreement is ≥ **0.85**. If no
K ≤ 1024 reaches 0.85 the round HALTS at stage 0: the searcher is not a
usable judge of specialist-vs-champion on threat states at affordable
cost; results doc, no bank. Cost of stage 1 is quoted from stage 0's
measured seconds per state at K*.

## 4. Stage 1 — the bank (~2–3 nights at K*)

Bank matches: v6.1 in all seats, with a clone shooter (sel v2) replacing
one seat in **50%** of matches (the router's shooter-match distribution
is where most tier-2 decisions occur; the search SEL attacker is too
costly to include — recorded as a limitation, §8), seed block
800,000,000 + m·1,000 [audited at freeze]; on every decision where
tier-1 fires the searcher rates every legal action at K*. Target: **≥
20,000 gated states with ≥ 6,000 from shooter matches**, split by seed
block into train (chunks 0..N−4) / holdout (last 4 chunks). Driver:
C++ `--threat-bank` mode (to be built): one process per 8-match chunk,
.done markers, r9_STOP honoured, ≤ R_CONC concurrent GPU searchers (from
the pace probe). Null contracts before any bank chunk: (i) the rebuilt
binary reproduces the r11 gate unit s0m00 bitwise; (ii) the bank mode's
gate bits equal the Python `gate_mask` of the v6.1 checkpoint on 2,000
recorded states (the diagnostic trace exports the gate); (iii) a chunk
re-run is bitwise identical.

## 5. Stage 2 — products, cheap loop and selection

- P1 trained on the bank's train split; reported on holdout: AUC,
  calibration, and the equity captured — mean (v[chosen] − v[champ])
  on holdout when routing by P1 at each θ vs by the confidence
  threshold at the same volume (the direct test of "judgment beats
  confidence").
- P2 trained (v6_distill.py recipe, ≥ 2 seeds — the seed rule); holdout
  agreement with the searcher's argmax and the equity captured by its
  argmax; epochs 2/3/4 as in v6 stage 3.
- Cells A/B/C assembled (assemble_r11_candidate.py extended; trace ==
  eager; rejects 556; gate-fires check).
- **Cheap loop (the r11 screens, same seeds → paired with E25's rows):**
  vec defense probe vs sel v2 / sel v1, 1,000 CRN matches, seed 760M;
  paired neutral-raw strength n=10,000 on unit seeds 1.1e9/1.2e9 (the
  r11 deals — every arm is paired per deal with E25's stored diffs).
- **Eligibility (per module):** D: Δ moons/match vs v6.1 ≤ −0.15 on
  BOTH clones (v6.1 itself is −0.42/−0.44 below the r7 ensemble; a
  further −0.15 is the least clone effect for which the n=256 search
  gate, SE ≈ 0.09, is reasonably powered); C: paired Δ/deal vs v6.1 ≤
  +0.030 (n=10,000, SE ≈ 0.02 paired — tighter than r11's 0.045
  because the r11 calibration puts 0.03/deal ≈ +0.006 placement, well
  inside the NI margin).
- **Selection:** among eligible modules, the one with the largest
  clone-defense gain; ties within 0.05 → lower cost. ONE module to the
  battery. No eligible module → the round closes with the P1/P2 holdout
  numbers and the frontier as its result.

## 6. Stage 3 — battery on the selected module (conjunctive; halt-default)
Comparator v6.1. (1) NI n=6,400 vs v6.1, fresh seed fixed in a file,
128 chunks × 50 on 8 processes; co-primaries as r11: placement UB95 ≤
+0.030, win-rate LB95 ≥ −0.025. (2) SEL defense gate: shards 0,1,4..11,
n=320, one match per process, 2-wide; PRIMARY paired vs **E25's r11
rows** on shards 4..11 (n=256; E25 = 1.500 moons/match), one-sided
α=0.05, fewer moons; gate-fires check (must differ from E25's rows and
the champion's). (3) Substrate verification. ALL PASS → 8th match-era
promotion on the user's word.

## 7. What results are allowed to mean
- Stage 0 halt → search is too noisy a judge at ≤ 1,024 dets; the
  program's §4.1.4/§4.2.3 routes close for the flat searcher; a tree
  or value-guided oracle would be a new proposal.
- Stage 0 go, P1 captures more equity than the confidence gate at equal
  volume on holdout, cell A or C promotes → routing by judgment beats
  routing by confidence (program §4.1.4 confirmed).
- P2's holdout argmax captures equity but cell B fails the screens →
  the searcher's threat-state preferences do not transfer to the
  played defense at the clone/strength instruments; recorded, as r2's
  whole-net failure was.
- Everything eligible fails NI → cost again; the router tier is not
  the lever, the specialist's play in low-confidence states is.
- No claim about human attackers; nothing served changes without the
  battery.

## 8. Threats to validity
- The searcher's rollouts play every seat with the champion policy, so
  a deliberate moon-shooter's intent is not modelled inside the
  rollouts; the searcher was nevertheless the strongest defender the
  league measured (r2 search defender; r7's search-vs-raw gaps), and
  the bank's labels are judged on the served match-equity objective.
- Bank matches use the clone shooter, not the search attacker (cost);
  the battery's defense gate uses the search attacker, so
  clone-specific labels would fail there, not promote.
- P1 labels depend on the specialist installed (B1); cell C's router is
  trained against B1's actions but deployed with P2's — a mismatch
  recorded as cell C's known weakness; cell A has no such mismatch.
- Two products, three cells, selection on noisy screens: the battery is
  fresh and one module only; selection bias in the screen numbers is
  disclosed as in r11.
- Match-aware labels at deal-level? No: the bank plays natural matches,
  so match context is real; the screens are deal-level as always.

## 9. Cost and ops
Stage 0: 500 states × (64+256+1024) dets × 2 seeds ≈ 1.3M rollout-
states — hours, quoted from a 20-state probe first. Stage 1: quoted
from stage 0's s/state at K*; target ≤ 3 nights (else the target count
is scaled down and recorded). Stage 2: P1 minutes; P2 hours per seed
(v6 stage-3 rows); screens ~6 h (as r11). Stage 3: NI ~6–12 h, gate
~8 h. Every unit chunked/resumable; one GPU stage at a time; preflight
+ the user's mode before each launch.

## 10. Execution
0. USER SIGNS → build (diagnostic trace, `--threat-bank`, bank/router/
   distill tooling) → null contracts → freeze record appended here.
1. Preflight + mode → stage-0 probe → stage 0 → go/no-go recorded.
2. Preflight + mode → stage 1 → bank checks → stage 2 → selection
   recorded; HALT for the user's mode.
3. Preflight + mode → stage 3 → results doc before narrative →
   promotion only on the user's word.

## 11. Decisions the user may strike at signature
- K grid {64, 256, 1024} and the 0.85 self-agreement bar.
- Clone-shooter share 50% of bank matches; ≥ 20,000 states.
- Three cells (A/B/C) vs two (A/B only).
- Screen bars D ≤ −0.15 / C ≤ +0.030; NI n=6,400; gate 2-wide.

Signature: user, "I sign, build the instruments" — 2026-09-26.

## 12. Freeze record — stage-0/1 instruments (2026-09-26 14:45, before any registered row)
- Diagnostic trace equity_data/threat_bank/v61_diag_882.pt md5 **6971d311**
  (make_r12b_diag_trace.py): served (logits, value) BITWISE equal to the
  champion-of-record trace 85ee0851 on 4,096 real obs-v2 rows; gate_lo ==
  HeartsHybrid.gate_mask; tier 2 ⊂ tier 1; trace == eager; rejects 556.
- SearchEval `--threat-bank` (+ `--bank-out/-k/-seeds/-max-states/-sample`),
  binary md5 **9039ee9c**; judge = the served match-aware flat searcher
  (556 trace 3a2abd36 + equity efdfee07, full rollouts, belief-weighted),
  one fresh SearchPlayer per (state, K, seed) with seed = unit seed +
  state·64 + k_index·8 + s. Clone shooter trace shooter_sel_v2.pt md5
  b8546453 (traced from 0c0a26b1, trace == eager). Record layout in
  search_eval.cpp / threat_bank.py (4048 B).
- Null contracts (all PASS): (i) 9039ee9c reproduces the r11 gate unit
  s0m00 bitwise; (ii) on the 120 probe records the gate bits and the
  champion / arm-a / B1 / ensemble argmax equal the Python eager
  checkpoint's on every record; (iii) the probe unit re-run is bitwise
  identical (485,792 B).
- Pace probe (throwaway seed 798,000,000, 8 matches, sample 1-in-8, 20
  states, solo, full speed): **413 s = 20.7 s per state for all six
  evaluations** (64+256+1024 dets × 2 seeds); gated states seen 176 in
  ~3.5 matches (≈ 50 per match with the clone present). Stage-0 quote:
  500 states ≈ 2.9 h solo, ≈ 1.5 h at 2-wide. The probe's 20 states
  were looked at only to confirm the analyzer runs; they are not used.
- Stage-0 layout (scripts/run_r12b_bank.sh stage0): 15 units × 8
  matches, seeds 799,000,000 + u·8,000, sample 1-in-8, ≤ 34 states per
  unit (≤ 510 total), both sources (odd matches carry the clone in seat
  mi % 4). Stage-1 layout: units of 8 matches at 800,000,000 + u·8,000,
  every gated state, K*, one seed. Seed audit: 798M/799M/800M unused
  before this round.
- Go/no-go implementation: threat_bank.py stage0 — K* = smallest K with
  preference self-agreement ≥ 0.85 on ≥ 30 preference pairs.
- Concurrency measured (user's question, 2026-09-26; throwaway seeds
  798M–798.024M, same 20-state unit config): solo 20.7 s/state; 2-wide
  17.4 s/state effective (each process ~1.6x slower); 4-wide 16.8
  s/state (each ~3x slower). The judge is GPU-serialised across
  processes, so concurrency buys ~20% at most. Rows are bitwise
  identical across concurrency levels. Stage-0 quote corrected: 500
  states ≈ 2.4 h at 2-wide (2.9 h solo); stage 1 will be quoted per
  state at K* from stage 0 with the same ~17 s/(6 evaluations) scaling
  in mind. R12B_CONC stays 2.

## 13. Stage-0 record (2026-09-26 17:59; equity_data/verdicts/r12b_stage0_readout.json)
510 states (15 units × ≤34; 3,060 records), 2 h 20 m at 2-wide, full
speed (16.5 s/state effective for the six evaluations). Preference
self-agreement (spec ≠ champ, |gap| > 1 SE in ≥ 1 seed): K64 0.885 on 78
pairs; K256 0.945 on 91; K1024 0.950 on 121. Argmax self-agreement
0.55 / 0.62 / 0.73. Mean gap SE 0.0155 / 0.0078 / 0.0039 equity. All
three nets agree on 23.3% of gated states (dropped from P1 training).
**§3.4 rule → GO, K* = 64** (smallest K ≥ 0.85 on ≥ 30 pairs).

## Amendment 1 (stage 1, pre-unblinding; 2026-09-26): bank K = 256, not K* = 64
Made AFTER stage 0's numbers were seen (disclosed): the §3.4 rule keys on
preference self-agreement (the router label), which K=64 clears (0.885);
but the distilled-specialist product imitates the per-action VALUES,
whose argmax self-agreement at K=64 is 0.55 (0.62 at 256) with twice the
gap noise — round 12's lesson (imitating a noisy oracle) applies. K=256
raises stage-1 cost ~4x in search time (≈ 11 h at 2-wide for 20,000
states, inside the registered 3-night cap). No bar, seed, product or
battery changes. Approved by the user: "Let's amend to k=256 full speed".

## 14. Freeze record — stage-2 tooling (2026-09-26 21:30, before any bank record is used)
- hearts_net.py: `RouterMLP` (882→256→256→1, ReLU) and hybrid gate kind
  **`mlp2:T_lo:theta`** = fires iff (router p > T_lo AND an opponent
  moon-alive) AND sigmoid(RouterMLP) > theta → the SPECIALIST plays, else
  the champion (no arm-a tier: P1's label is specialist-vs-champion).
  Checkpoints carry `router2_sd`. Validations (assemble_r12b_candidate.py
  --validate, random RouterMLP, 4,096 real rows): theta=1.0 == the raw
  champion's argmax on every row; theta=0.0 == the r10 B1 candidate
  d5222b1d BITWISE; gate_mask == forward's routing (0 ungated rows differ
  from the champion); v6.1 710c2102 and r7 8d7816d1 still load and match
  their released traces bitwise; mlp2 trace == eager, rejects 556. PASS.
- Cells: A = mlp2 + B1 (50492c6d) + P1; B = moonhead2:0.1:0.26 + P2;
  C = mlp2 + P2 + P1. Assembler asserts trace == eager / rejects 556.
- **P1 recipe (r12b_router.py):** label y = 1 iff v[B1 act] − v[champ act]
  > hypot(se) on records where the two actions differ and are legal;
  balanced BCE, Adam 3e-4, wd 1e-4, batch 256, 30 epochs, best holdout
  AUC epoch kept; holdout = last 4 bank units by file order. Reported:
  AUC, 10-bin calibration, equity captured at matched volumes (v6.1's
  tier-2 volume and 75/50/25% of tier-1) vs routing by p_max, the
  oracle ceiling (fire iff gain > 0) and always-B1.
- **P2 recipe (r12b_distill.py):** init B1; value/belief/moon/points
  heads frozen (2,694 params); loss = KL(softmax(v/τ) ‖ π) over legal
  actions, per-record weight **w = min(1, (v_best − v_second)/SE_pair)**
  — added at this freeze after the stage-0 smoke showed plain soft
  targets teach uniformity (76% of K=256 states have gap < 1 SE); Adam
  1e-5, batch 256, epochs 1–4 snapshots, **τ ∈ {0.0057, 0.0019}** (the
  stage-0 K=256 mean per-action SE, and a third of it), **2 seeds** per
  τ. Selection of (τ, seed, epoch) for cells B/C: highest holdout
  equity captured by the net's argmax, subject to holdout entropy ≤ 1.0
  (B1's is 0.77); reported next to the searcher's own captured equity
  (ceiling), B1's and arm a's.
- Smoke tests on the stage-0 records (mechanics only; those records are
  not stage-1 data and no product is trained on them): both trainers run
  end to end; numbers not read.
- Stage-1 pace (first two units, 2-wide): 3.0–3.9 s/state per process,
  ~1.7 s/state effective → 20,000 states ≈ 9.5–11 h. The bank processes
  started 19:27 (the background launch was queued behind ~1 h of
  foreground validation/smoke work — an ops note: launch first, build
  after).

## 15. Stage-1 record and stage-2 run plan (2026-10-03 20:45, before any bank record is used)
Bank: 64 units, **23,082 judged states at K=256** (15,705 from
clone-shooter matches, 7,377 self-play; tier-2 share 41.5%); train
21,635 / holdout 1,447 (last 4 units). One pause (user, 2026-09-26
22:39 → resumed 2026-10-03 12:19; 18 units kept, 2 in-flight units
replayed). Wall time ~3 h 06 m + 8 h 11 m at 2-wide. Gate bits and all
three nets' actions match Python on a full bank unit (u030, 397
records, 0 mismatches). No bank record was read for anything else.
Stage-2 driver scripts/r12b_stage2.py (resumable; preflight per unit).
Details fixed here, pre-data: census = v6.1 self-play, 1,000 matches,
seed block 771,000,000, recording only the RouterMLP probability on
tier-1 states (thetas at the 25/50/75th percentiles); screens' strength
units use base = the r7 ensemble exactly as in r11 so each arm's
per-deal diffs pair with E25's stored rows (cost vs v6.1 = arm − E25
per deal); the cost screen is run only on modules that pass D (a module
failing D cannot be selected, so its cost is not needed for the
selection — recorded as unmeasured in the frontier).
