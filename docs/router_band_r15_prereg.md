# League r15: the tier-1 band — pre-registration (SIGNED 2026-12-16)

Drafted 2026-12-16. Nothing has been built for it or run under it.

## 1. Why this round exists
v6.2 is `moonhead2:0.1:0.17`: the champion 8a89da90 plays unless an
opponent is moon-alive and the router's max opponent moon probability p
exceeds 0.10; in 0.10 < p ≤ 0.17 the router net itself (arm a,
a9653255) plays ("tier 1"); above 0.17 the B1 specialist (50492c6d)
plays ("tier 2").

The exploratory moon replay (docs/moon_replay_results.md; seed block
1,730,000,000; training-eligible opponents only) measured every v6.2
intervention by replaying 8a89da90's card instead:
- **Tier 1 is worth −0.12 points per intervention (SE 0.09, z −1.3):**
  no measurable value, and a small cost on deals without a moon (−0.06,
  z −1.4). Tier 2 is worth +0.39 (z 5.1).
- At about 4,100 tier-1 interventions per 9,000 deals, tier 1 costs
  v6.2 roughly 0.055 pts/deal on that field (not significant; single
  interventions are not additive).
- The cost-aware re-read found the cheapest missed moon stops inside
  this band (median p 0.157), missed by both nets alike, so handing the
  band to 8a89da90 is not expected to stop more moons; the hypothesis
  is that it stops paying for tier 1's interventions.

History this round must respect:
- r7 promoted arm a playing everything above p 0.10 as "defense at ~zero
  cost", and r11 kept arm a in 0.10 < p ≤ T_hi for that reason; r11
  held T_lo at 0.10 and excluded single-tier arms. Whether arm a's
  defense lives in the 0.10–0.17 band, now that B1 plays above 0.17,
  was never measured. **This round's defense checks exist for that.**
- Prior-run check (2026-12-16): no doc or verdict varies T_lo or removes
  tier 1.

## 2. Candidates (FIXED) and comparator
Same three nets as v6.2, md5-checked; only the gate's lower threshold
changes. No training, no new net, no new gate kind.

| candidate | gate | tier 1 plays |
|---|---|---|
| **R0** | `moonhead2:0.17:0.17` | never (champion below 0.17, B1 above) |
| **R50** | `moonhead2:0.13:0.17` | the top half of v6.2's tier-1 band |

- R50's T_lo is set by an outcome-blind census: the median p over v6.2's
  10,506 tier-1 decisions in the moon replay's play files is 0.1280,
  rounded to 0.13 (quartiles 0.113 / 0.147). No outcome entered it; the
  block is the replay's, already seen.
- **Comparator everywhere: v6.2** (d6990fa1 / trace 228c8f35).
- Serving: the gate keeps its moon-alive conjunct, so the site's champion
  short-circuit stays valid; a promoted candidate needs weights and
  MODEL_MD5_EXPECT only.
- No other threshold, net or gate is added after data.

## 3. Instruments and null contracts (all before any outcome)
Assembler `assemble_r15_candidate.py` (r14 pattern) builds each
candidate as one 882-input module plus trace and asserts:
1. **Equivalence** on the first 4,096 v6-bank holdout rows:
   - candidate ≡ v6.2 bitwise on every row outside 0.10 < p ≤ T_lo (or
     where no opponent is moon-alive);
   - on rows inside that band, candidate ≡ the champion bitwise;
   - the same code with T_lo = 0.10 rebuilds v6.2 bitwise everywhere;
   - non-vacuous: the candidate's argmax differs from v6.2's on some row.
2. **Trace ≡ eager** on 512 rows; the trace rejects 556-dim input.
3. **Components** tensor-equal to 8a89da90 / a9653255 / 50492c6d.
4. **Gate fires (C++ side)** before any C++ measurement: the candidate's
   output for one match on a fixed seed differs from v6.2's.
5. **Screen instrument:** `scripts/moon_replay.py play` gains `--arm-a`
   (the candidate checkpoint) and `--block`; with neither given it must
   reproduce three chunks of the moon replay's play files byte for byte.
   v6.2's router-replica check stays on in every run.

## 4. Stage 1 — screen and mechanical selection (estimation, not a claim)
- **Points on a moon-heavy training-eligible field:** the moon replay's
  field (shooter clones agg_v1b, sel_v1, sel_v2 as one family; 8a89da90;
  v6.1; tau 1.0 noise variants; 9-table block schedule), candidate as
  arm a and v6.2 as arm b in the same seat of the same deals, zero
  context. **n = 18,000 deals per candidate**, two 9,000-deal units on
  seed blocks 1,732,000,000 and 1,733,000,000 (audited unused), the same
  deals for both candidates so R50 − R0 is paired too.
  - Power, stated in advance: if tier 1 costs ~0.055/deal and the paired
    SD is about 3, SE ≈ 0.022 and z ≈ 2.5; at 9,000 deals it would be
    about a coin flip, hence 18,000.
- **Defense retained:** vectorized clone defense probe
  (defense_probe_vec.py), 1,000 CRN-paired matches vs `shooter_sel_v2`
  and held-out `shooter_sel_v1`, seed block 760,000,000 as in r11, r12′
  and r14, for R0, R50 and v6.2. Reported: Δ moons/match vs v6.2.
- Reported, no band: moons conceded and points on deals without a moon,
  by table type; and each module's paired reading against v6.2 on the
  moon-defense position set (scripts/moon_defense_set.py, set md5
  1596efbb: 1,109 stop and 2,000 false-alarm positions from the moon
  replay; docs/moon_replay_results.md). The set is seen data and never
  enters eligibility or selection.

**Eligibility** (both required):
- **S:** Δ points/deal vs v6.2 < 0 at one-sided p < 0.05 (z ≤ −1.645,
  n = 18,000).
- **D:** Δ moons/match vs v6.2 ≤ +0.10 against both clone attackers
  (r14's bar: about 3 probe SEs, under half of v6.2's gain over v6.1).

**Selection:**
- Both eligible → **R50 only if R50 beats R0 on the paired screen
  (R50 − R0 < 0, one-sided p < 0.05)**; otherwise R0, the simpler gate.
- One eligible → that one.
- **None eligible → the round closes with the screen table; no battery.**

## 5. Battery on the selected candidate (conjunctive, halt-default, raw-only promotion)
### 5.1 Confirmation on fresh deals
The screen's points measurement on fresh blocks 1,734,000,000 and
1,735,000,000, n = 18,000. **Pass: Δ points/deal < 0, one-sided
α = 0.05.** This is the round's superiority claim, measured on deals no
selection has seen.

### 5.2 Match gate vs v6.2: non-inferiority
scripts/run_match_gate.py, mixed anchors, n = 6,400, 128 chunks × 50,
ONE fresh explicit seed fixed in equity_data/r15/ni_seed.txt before
launch. **Pass: placement UB95 ≤ +0.030 and win LB95 ≥ −0.025.**
Superiority z reported. On anchor tables tier 1 rarely fires, so no
gain is expected here; this guards ordinary match play.

### 5.3 Mixed evaluation field: Stage B guard (its first use)
docs/mixed_eval_field_prereg.md §7 exactly: G1 (UB95 Δpts ≤ +0.05),
G2 (no family Holm-rejects Δ ≤ +0.15), G3 (placement UB95 ≤ +0.030); G4
reported only (§15). Sub-block 2,000,000,000 (the first in order of
use); the use is logged in equity_data/mixed_field/uses.jsonl whatever
the outcome. **Pass = G1 and G2 and G3.**

### 5.4 Defense non-inferiority vs the search attacker
The SEL defense gate, one match per process (r13/r14 convention,
2-wide). The candidate plays the 512 matches on which v6.2's rows exist
(r13's E50 rows: gate_e50 on r11 shards 4..11 and ext_e50 on fresh
shards 850,000,000 + j·1e6). Gate-fires (§3.4) first; the engine must
reproduce one r13 row bitwise, otherwise both modules rerun on the
fresh shards. **Pass: paired Δ moons/match UB95 ≤ +0.15.**

### 5.5 Guard
Substrate unchanged (search 3a2abd36, equity efdfee07, served weights,
Hall_of_Fame champion files); candidate components tensor-equal to
their sources; gate string as registered.

### 5.6 Order and halts
1. Build and null contracts.
2. Screen, then selection. [No eligible candidate: CLOSE.]
3. Confirmation. [Fail: HALT.]
4. Match gate. [Fail: HALT.]
5. Mixed-field guard. [Fail: HALT.]
6. Defense NI. [Fail: HALT.]
7. Guard → results doc before narrative → **promotion only on the
   user's word.**

## 6. What results are allowed to mean
- **All pass:** on moon-heavy tables the selected gate scores more points
  than v6.2 on fresh deals, without losing ground in matches against the
  anchors, against unseen styles, or in moon defense against the search
  attacker. Tier 1's interventions (all or half) were a cost. The
  candidate replaces v6.2.
- **Screen closes the round:** at this precision, removing tier-1
  interventions does not show up as points on the moon-heavy field, or
  costs clone defense. Tier 1 stays; the replay's −0.12 per intervention
  was noise or does not add up. B (a shooter-aware oracle for the
  specialist) is not triggered by this round.
- **Confirmation fails after a screen pass:** the screen's gain did not
  replicate on fresh deals; no promotion.
- **Match gate, mixed field or defense NI fails:** removing tier 1 costs
  match play, unseen-style robustness or search-attacker defense;
  recorded; no promotion.
- No claim about human opponents. One draw per gate.

## 7. Threats to validity
- **Post-hoc field choice.** The screen field is where the hypothesis
  came from (fresh seeds, same field). That is why superiority must
  replicate on fresh deals and three non-inferiority checks on other
  fields follow.
- **Clone-specific defense.** The clone probe has overstated and
  understated defense before (r6, r8); the search-attacker NI decides.
- **Seen census block.** R50's threshold comes from the replay's block;
  only the p distribution is used, never an outcome.
- **Single-decision values are not additive;** the screen measures the
  whole gate change.

## 8. Cost (measured rows; durations from docs/speed_ledger.md)
- Build and null contracts: minutes.
- Screen points: the moon replay's play step on this field took 3,867 s
  per 9,000 deals with both arms at 16 processes (instrumented, v6.2 as
  one arm), so about 1.1 h per unit: **about 4.3 h** for two candidates
  × two units at full speed.
- Clone probes: r12′ took 261 s per attacker for three modules plus base;
  about 10 min.
- Confirmation: about 2.2 h.
- Match gate n = 6,400: 6 h 01 m (r11 at headroom 0.25; r13 at full
  speed).
- Mixed-field guard: 4.67 h at 16 processes for a candidate as fast as
  8a89da90 (D2); this candidate is as slow as v6.2, so somewhat more.
- Defense NI: 512 units; r13 took 8 h 42 m for 320 at 2-wide, so about
  14 h.
- **Total if everything runs: about 31 h.** About 4.5 h if the screen
  closes the round.

## 9. Execution
0. USER SIGNS → freeze record: code md5s (hearts_net.py, assembler,
   moon_replay.py, drivers), seed audit, null contracts.
1. Preflight + mode → screen → selection (results table before any
   battery).
2. Preflight + mode → each battery step in §5.6 order; halt-default.
3. Guard → results doc → promotion only on the user's word.
4. If the round's result says tier 1 was a cost (all pass, or the screen
   passes and a later step fails for a reason unrelated to points), B is
   lined up as the next draft; otherwise B waits for a new reason.

## Signature
- [x] Signed by the user in session on 2026-12-16 ("I sign the r15
  prereg"), after the draft was committed (4fc0738); recorded 19:27 PST.
  No outcome of this round existed at signing.

## 10. Freeze record (2026-12-16 19:27 PST, before any screen outcome)
- **Code md5s:** hearts_net.py 0ad5f6ec; assemble_r15_candidate.py
  c7cc5707; scripts/moon_replay.py a597a42f; scripts/moon_defense_set.py
  3ada6982; scripts/r15_stage1.py 2c09aa8b (stage-1 driver with the §4
  readout built in); scripts/r9_preflight.py b48fdf7b (research-process
  list now includes moon_replay, moon_defense_set and stage-1 drivers);
  defense_probe_vec.py 69e07543.
- **Nets:** R0 909e209b (trace c822a2c9), R50 a8de710c (trace
  506f52c6), v6.2 d6990fa1, shooter_sel_v2 0c0a26b1, shooter_sel_v1
  f5707496. Components asserted 8a89da90 / a9653255 / 50492c6d.
- **Null contracts (all before signing, no outcome read):**
  1. equivalence on 4,096 holdout rows (457 gated): T_lo 0.10 rebuilds
     v6.2 bitwise; R0 (177 band rows) and R50 (98) equal v6.2 outside
     the band and the champion inside it, bitwise; argmax differs from
     v6.2 on 64 / 35 rows; PASS.
  2. trace == eager on 512 rows, trace rejects 556: PASS both.
  3. components tensor-equal: PASS both.
  4. gate fires (C++): runs before the first C++ measurement (§5.4).
  5. moon_replay.py a597a42f with no new options reproduces the moon
     replay's play chunks 0-2 byte for byte: PASS.
- **Moon-defense set:** set 1596efbb, null contract PASS (8a89da90 and
  v6.2 reproduce all of their own positions); v6.2's evaluation on it is
  the report-only reference.
- **Dry run of the driver** (scratch blocks 1,738,000,000 and
  1,739,000,000, probe seed 1,739,500,000, toy sizes, position-set evals
  stubbed): every unit ran, a rerun skipped every finished unit, the CRN
  integrity check passed, and the readout's mean and SE equal an
  independent recomputation. Blocks 1,738M–1,739.5M are scratch and never
  measure anything in this round.
- **Seed audit:** 1,732,000,000–1,735,999,999 unused in docs, scripts
  and verdicts (one hex-digit false positive in
  equity_data/mixed_field/fidelity/mathvec.json). Probe block 760,000,000
  is the registered convention (r11, r12′, r14), CRN with v6.2.
- **Not yet frozen:** the confirmation, match-gate, mixed-field guard and
  defense-NI drivers and readouts. Each is written, checked on scratch
  data and appended here with its md5 before its step runs; the match
  gate's seed goes in equity_data/r15/ni_seed.txt before launch.
