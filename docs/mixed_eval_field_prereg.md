# Mixed evaluation field — pre-registration (SIGNED 2026-12-15 00:57 PST)

Drafted 2026-12-15 from docs/mixed_eval_field_sketch.md and the user's
decisions of 2026-12-14/15. Signed 2026-12-15 00:57 PST (see Signature).
Nothing was built or run before signing.

> **Attribution note (added 2026-12-16, after signing; changes nothing
> registered).** "Bruno's rules-bot, search-bot and moon-attacker" in
> this document means our ports of Bruno Tourwé's bots from
> [hearts-bench-findings](https://github.com/brunotourwe/hearts-bench-findings)
> @ 67b285e (third_party/hearts_bench_ports/, published with his
> permission). The ports are not affiliated with or endorsed by him, any
> bugs are ours, and results from them are our measurements, not his
> bench's. Our search-bot runs without its 900 ms deadline (§4), so its
> figures here are not directly comparable with his.

## 0. Summary
Build a held-out evaluation field of opponent styles the main net has
never trained against, validate it as an instrument (Stage A), and
register how it guards future candidates (Stage B).
- **Role:** a guard beside the champion match gate, not a replacement.
  The match gate still decides "better"; the field checks that a
  candidate is not worse against unseen styles.
- **Objectives:** deal points with zero context (primary, cheapest per
  unit of precision) **and** placement in matches to 100 with true
  context (a required guard, not only a report).
- **Match awareness is guarded directly:** every candidate's
  true-context vs zero-context placement gap must not shrink against
  v6.2's own gap.
- Stage A validates the field and sets every n and margin by rules
  fixed here, before any candidate is scored.

## 1. Why
- **Field split diagnostic (docs/field_split_results.md, reading O):**
  the search judge's edge is an edge against champion-like opponents.
  Against v3-m7 anchors it keeps about 40% of it. Which net continued
  at the deciding seat made no difference. A gain measured in one
  opponent family is a claim about that family.
- Almost every strength number this project gates on uses the
  champion's lineage or the v3-m7/v4-m10 anchors. Humans, the site's
  real opponents, are neither.
- **Match awareness is a core property of the project.** The field must
  not let a candidate trade it away unseen. Points alone could: a
  zero-context points field cannot see match play, and a league PPO run
  trained on single deals with context zeroed gets no reward for using
  context. This prereg guards against the first; §2 commits the second
  to the league prereg.

## 2. What the field is for
1. **Guard for any change to ordinary play** (Stage B, §7). A candidate
   must pass the champion match gate as today, **and** the four guards
   G1–G4 here.
2. **Evaluation side of a future league PPO program.** Not registered
   here. Forward commitments, to be written into that program's own
   prereg:
   - the training/held-out split of §3 is binding and fixed before any
     training;
   - training episodes are full matches with true context and a
     placement-based reward;
   - in that program the field's placement result is **co-primary**
     with the match gate, not points alone.
3. **Graduation path.** After the field has scored at least 3
   candidates whose match-gate result is known, and agreed in sign with
   the match gate on each of them (or disagreed in a way the user has
   reviewed), the user may make it co-primary for ordinary candidates
   by a new signed prereg. Not automatic.

## 3. Members and the split
Selection principle: behavioural diversity, not strength.

**Correction to the sketch and to the 2026-12-15 recommendation.**
Two facts found while drafting change the split:
- **v4-m10 is not unseen.** Since 2026-07-28 the match gate alternates
  a v3-m7 field and a v4-m10 field by match index (match_eval.py,
  "anchor diversification"). Every match-gate decision since has used
  it. It cannot be a never-seen member.
- **Bruno's three bots share one core.** search-bot rolls out with
  rules-bot in all four seats and keeps rules-bot's card unless another
  beats it by a margin; moon-attacker plays as rules-bot once its moon
  run is dead. They are variants of one hand-written family, not three
  independent styles.

So the split has three tiers instead of two:

| tier | members | status |
|---|---|---|
| **T: training-eligible pool** | 8a89da90, v6.1 (710c2102), v6.2 (d6990fa1), arm a (a9653255), arm b (8b1d1551), shooter_agg_v1b, shooter_sel_v1, shooter_sel_v2 | may be trained against; never part of the held-out field |
| **H1: never trained against, seen in selection** | v3-m7 (legacy_v3_pass238), v4-m10 | today's gate anchors. Held out from any training; their use in selection is acknowledged |
| **H2: never seen** | Bruno's rules-bot, search-bot, moon-attacker (MIT, commit 67b285e), ported | held out from training and from every selection decision before this field |
| **H?: conditional** | early v5-M (milestone 1784120250) | held out only if the diversity check (§6 A4) separates it from 8a89da90, its post-PPO child. Otherwise it moves to T |

- **Noise variants follow their base.** Nets: temperature τ = 1.0.
  Scripted bots: ε-random (with probability 0.25 play a uniformly random
  legal card, seeded). A variant is in the same tier and family as its
  base and never counts as a separate family.
- **Excluded:** Bruno's cheat bots (see hidden hands); xinxin (outside
  this instance's scope); human-behaviour clones from site logs (player
  data; the user's default is no).
- **Sealed confirmation set: none at launch** (decided at signing). The
  user had accepted one or two sealed members before the corrections
  above; with H2 being one family, sealing a member would leave the
  open field with about two families. Instead:
  - every Stage B use draws a fresh seed block (§9), so no use reuses
    deals;
  - every use is logged (§7), and after 10 uses the field is reviewed
    for refresh;
  - a sealed member is added as soon as an independent new family
    exists (a second external bot, or a new hand-written style by
    someone outside this project).

## 4. Harness and ports (user decision 2026-12-14)
Every member runs in this project's own harness and engine.
- **Driver:** a new mixed_field.py (with a scripts/ launcher, `__main__`
  guarded), built on match_eval.py's paired match loop and the neutral
  raw deal loop.
- **Ports:** Bruno's rules-bot and moon-attacker are ported to Python.
  search-bot is ported to Python first. If the Stage A pace probe shows
  it dominates cost, it is ported to C++ before any validation run. That
  choice is recorded at freeze, before any outcome.
- **search-bot's deadline.** The original falls back to rules-bot when a
  900 ms wall-clock deadline fires. That makes its play depend on the
  machine. The port removes the deadline; the fidelity check (A1) runs
  the original with the deadline disabled too.
- **Rules.** Bruno's rules (v1.1.0, classic Black Lady) agreed with this
  engine on legal sets and pass targets in the 2026-12-12 adapter check.
  The ports run on this engine's rules; legality is enforced every
  decision (null F3).

## 5. Table design
- **Seating.** The candidate takes one seat. The other three seats are
  drawn from the held-out field (H1 ∪ H2, plus H? if it qualifies) by a
  fixed, seeded schedule:
  - about 1/3 of tables homogeneous (three of one member), 2/3 mixed;
  - stratified so each family fills an equal share of opponent seats;
  - within a family, base and noise variant split its share evenly.
- **Pairing** (as match_eval.py): candidate and reference (v6.2) each
  play the same seat of the same deal sequence against the same
  opponent draw, one match (or deal) per side per seed.
- **Three run types:**

  | run | unit | context | used for |
  |---|---|---|---|
  | P | single deals | zero (as neutral raw) | G1, G2 |
  | L | matches to 100 | true | G3, G4 |
  | Z | matches to 100 | zeroed for the candidate seat | G4 |

- **Sign convention:** Δ = candidate − v6.2. Positive is worse (points
  conceded per deal; mean placement, 1 = best).

## 6. Stage A — instrument study (registered; before any candidate)
Halt-default: any failure stops the stage and is reported. Building
and fixing the ports until A1 passes is instrument construction, not an
amendment; no validation outcome (A3–A6) is read before A1 and the null
contracts pass and the freeze record is written.

- **A1, port fidelity** (against Bruno's original code at 67b285e, run
  unmodified in his referee):
  - rules-bot and moon-attacker are deterministic: **exact agreement**
    on 10,000 play positions and 1,000 pass positions recorded from his
    referee. Any disagreement halts.
  - search-bot, deadline disabled in both, same seeds: exact agreement
    on 2,000 play positions. If his seed derivation cannot be
    reproduced exactly, halt and report; no fuzzy match is accepted.
- **A2, null contracts:** §8, all before A3.
- **A3, exact A/A:** v6.2 against v6.2 through run types P, L and Z on
  one chunk each. Every paired difference must be **exactly 0**. That
  proves pairing and common random numbers. (An exact-zero SE is
  expected here and nowhere else: experiment rule #3.)
- **A4, diversity:** pairwise argmax agreement on a fixed set of 5,000
  states drawn from A3's tables, all members (T, H1, H2, H?), base
  policies only.
  - Two held-out members agreeing on ≥ 90% count as **one family** for
    G2 and for the minimum count.
  - A held-out member agreeing ≥ 90% with any T member leaves the
    held-out field (this decides H?).
  - **Minimum:** at least 3 distinct held-out families, at least one of
    them non-neural. Otherwise halt.
- **A5, discrimination** (fresh seeds; sizes from the n rule below):
  - **D1, sanity:** v3-m7 as candidate vs v6.2. Must be worse on P and
    L with z ≥ 3. Failing halts.
  - **D2, agreement with the match gate:** 8a89da90 as candidate vs
    v6.2 on L. The match-gate history (v6.1 and then v6.2 promoted over
    that lineage) predicts v6.2 better. Read as:
    - **agrees:** z ≥ 1.645 for v6.2 better;
    - **inconclusive:** |z| < 1.645;
    - **contradicts:** z ≤ −1.645. Not a halt, but a headline result:
      champion-lineage gains do not transfer to unseen styles. The
      field is then not used as a guard until the user reviews.
  - D2 on P is reported, no band.
- **A6, context value:** v6.2 true context (L) vs v6.2 zeroed (Z),
  paired. The gap g = place(Z) − place(L), positive = context helps.
  - **If z(g) ≥ 2:** the G4 margin is m_C = ½ ĝ (G4 then requires a
    candidate to keep at least half of v6.2's measured context value,
    within its CI).
  - **Otherwise:** G4 is reported only, and the results doc states that
    match awareness's value was not detectable on this field at this n.
    That is itself a finding about the field, not a reason to drop the
    match gate.
- **A7, cost:** a ledger row per 1,000 units of each run type (P, L, Z)
  at the frozen configuration, measured on the variance pilot.

**The n rule** (decided now, read on a variance-only pilot):
- A pilot of fresh seeds (v6.2 vs 8a89da90; 400 matches L and Z, 2,000
  deals P) is read by a variance-only script that prints the per-unit
  SD of each paired difference and never a mean, sign or z. Its data
  are discarded afterwards and never enter A5, A6 or Stage B.
- For each guard, n is the smallest multiple of the chunk size with
  SE = SD/√n ≤ m / 2.487, i.e. 80% power to pass the non-inferiority
  guard when the true Δ is 0 (z₀.₉₅ + z₀.₈₀ = 1.645 + 0.842).
- A5 and A6 run at the Stage B sizes, so Stage A is a full dress
  rehearsal of one guard use.
- If one guard use (all run types, candidate plus reference) would cost
  more than **24 h** of measured local time, the user
  chooses between that cost and a wider margin before Stage B; nothing
  is auto-adjusted.

## 7. Stage B — the guard (rules fixed now; n and m_C from Stage A)
For a candidate already through its own screen, on a fresh seed block:

| guard | run | statistic | passes if | margin |
|---|---|---|---|---|
| **G1** points | P | mean Δ points per deal over the field | UB95(Δ) ≤ m_P | m_P = +0.05 pts/deal |
| **G2** worst member | P | Δ per held-out family | no family where Holm (α 0.05 over families) rejects H₀: Δ_k ≤ m_W | m_W = +0.15 pts/deal |
| **G3** placement | L | mean Δ placement | UB95(Δ) ≤ m_L | m_L = +0.030 (the project's standing NI margin) |
| **G4** match awareness | L and Z, both arms | shrink = g_v6.2 − g_cand | UB95(shrink) ≤ m_C | m_C = ½ ĝ from A6 |

- UB95 is the one-sided 95% upper bound; SEs clustered by seed.
- **G2 is a harm detector**, not a per-member non-inferiority test:
  per-member NI would need far larger n. It fails a candidate that is
  shown to be worse than v6.2 by more than m_W against any one style.
- **Pass = G1 and G2 and G3 and G4** (G4 only if A6 enabled it).
- **Always reported, no band:** superiority z for G1 and G3; per-member
  Δ on P and L; moons conceded and made per family; the candidate's own
  g.
- **Use log:** every use appends to equity_data/mixed_field/uses.jsonl
  (candidate md5, seed block, outcome). Review for refresh after 10
  uses (§3).
- Held-out members are never used for tuning, early stopping,
  hyperparameter choice or checkpoint picking — only inside a
  registered guard use.

## 8. Null contracts (all before A3; halt on any failure)
- **F1, determinism:** one chunk of each run type, run twice, is
  byte-identical.
- **F2, pairing:** within a seed, both arms see the same deals, the same
  seat, the same opponent draw (hash per seed, both arms).
- **F3, legality:** every card and pass from every member, ported or
  neural, is legal in this engine.
- **F4, schedule:** the realized opponent-seat shares per family match
  the schedule within ±1 seat per 1,000.
- **F5, context:** in run Z the candidate seat's match-context inputs
  are exactly zero and in run L exactly the true values; opponents'
  inputs are unchanged between L and Z.
- **F6, noise variants:** τ and ε variants differ from their base on a
  non-zero share of decisions, and repeat exactly under the same seed.
- **Seed audit:** the seed blocks of §9 are unused in the repo before
  this.

## 9. Seeds
- Stage A: 1,950,000,000 + offsets (pilot, A3, A5, A6 in disjoint
  sub-blocks fixed at freeze).
- Stage B: 2,000,000,000 – 2,100,000,000, one 1,000,000-wide sub-block
  per use, in order of use.
- Audited unused at freeze.

## 10. What results are allowed to mean
- **Stage A passes (A1–A4, D1; D2 agrees or inconclusive):** the field
  is a validated guard; Stage B rules apply to the next ordinary-play
  candidate.
- **D2 contradicts:** the field and the match gate disagree on a known
  ordering. Neither is sole judge until the user reviews. Likely
  meaning: recent gains are partly champion-family-specific, the
  concern the field split raised.
- **A6 not detected:** G4 reported only; stated as a property of the
  field.
- **Out of scope:** humans; any training; promotion (this prereg
  promotes nothing). The field measures robustness against these
  styles, not general strength.

## 11. Execution
0. USER SIGNS → build ports, mixed_field.py, launcher → A1 (iterate the
   ports until it passes) → null contracts F1–F6 → freeze record (md5s,
   seeds, port language choice).
1. Variance pilot → n rule → cost rows → quote. If over the cost cap,
   the user decides.
2. Preflight + the user's mode → A3, A4, A5, A6 → results doc and
   ledger rows.
3. Stage B applies from the next candidate onward.

One pre-unblinding amendment per stage (docs/experiment_rules.md).

## 12. Decisions settled at signing
1. **Sealed set:** none at launch (§3).
2. **Margins:** m_P +0.05 pts/deal, m_W +0.15 pts/deal, m_L +0.030
   placement; m_C = ½ ĝ from A6.
3. **Cost cap per guard use:** 24 h of measured local time (§6).
4. **Tiering:** the three-tier split of §3, with v4-m10 in H1 rather
   than never-seen.

## Signature
Signed: the user, 2026-12-15 00:57 PST ("sign it with no sealed set and
the proposed margins"), on the draft as presented:
- no sealed member at launch; fresh seed block per use, use log, review
  after 10 uses;
- margins m_P +0.05 pts/deal, m_W +0.15 pts/deal, m_L +0.030 placement,
  m_C = ½ ĝ from A6;
- the 24 h cost cap and the three-tier split of §3, as drafted;
- Stage A (A1–A7, null contracts F1–F6, the variance-only n rule) and
  the Stage B guards G1–G4.

No mode was given; each launch takes the user's mode at preflight. The
freeze record follows as §13 once the ports pass A1 and the null
contracts pass.

## 13. Freeze record (2026-12-15 19:58 PST, before any validation outcome is read)
No A3–A6 run has started. Nothing below was chosen after seeing a Δ,
mean, sign or z from this field.

- **G2 attribution (user decision, 2026-12-15).** Δ_k for family k is
  computed on **homogeneous tables only** (all three opponents from
  family k), paired by seed and clustered by seed as for every guard.
  - **Why:** with three families, every mixed table seats one opponent
    from each, so mixed tables carry no information that separates the
    families. Seat-weighting would pull every family's Δ toward the
    common mixed-table mean and could hide the one-style harm G2 exists
    to detect.
  - Mixed tables count fully in G1. Per-family figures from mixed tables
    are reported as information, with no band.
  - **n rule for G2:** the pilot's per-family SD is read on homogeneous
    P tables only, and G2's n is the smallest whole number of schedule
    blocks with SD_k/√(homogeneous tables of family k) ≤ m_W / 2.487 for
    every family. As registered, the largest n over the guards is used.
- **Port language (§4).** search-bot's rollout loop (play each candidate
  out in each sampled world with rules-bot in all four seats) runs in
  C++; world sampling, the root rules-bot answer and the margin rule
  stay in Python.
  - **Pace measurement** (single process, 18 P deals, idle machine,
    Python rollouts): 45.1 s wall, of which rollouts 28.4 s (63%) and
    world sampling 0.44 s. Rollouts dominated cost, so they were ported.
  - **Checks, all exact:**
    - against the Python loop, play by play, on A1's recorded positions:
      0 differences in 179,892 rollouts (5,145,136 plays) and 2,000
      search-total rows (cpp_check/equiv.json 9216eb2d);
    - A1 rerun with the C++ loop: 0 disagreements
      (cpp_check/a1_cpp.json 6f676212);
    - the null run with C++ rollouts gives chunk files byte-identical
      to the Python run's (all six).
  - Speed on the null run (same configuration): P 126.8 → 34.5 s,
    L 201.3 → 71.1 s, Z 190.4 → 71.9 s (docs/speed_ledger.md).
- **A1** (equity_data/mixed_field/fidelity/a1.json 31372009; rows
  a1_rows.jsonl 17d1f452): 0 disagreements on 11,000 seeds, 10,000
  play and 1,000 pass positions each for rules-bot and moon-attacker,
  and 2,000 search-bot positions. It ran under the scripts' earlier
  names (scripts/bruno_port_record.js, scripts/bruno_port_fidelity.py),
  renamed to hearts_bench_port_* before the first commit; the A1 rerun
  above used the renamed fidelity script.
- **Null contracts F1–F6** (seed 1,950,000,000; candidate 8a89da90 vs
  v6.2; nulls/nulls.json 3dddbc0e, C++ run nulls_cpp/nulls.json
  7a323220): all PASS, plus FX (the gate-first forward equals the full
  forward on 3,024 of 3,024 decisions).
  - **F4 as implemented:** the ±1-seat-per-1,000 test is read on
    whole-block prefixes of the schedule (deviation 0.0 per 1,000 over
    up to 20,007 tables). Arbitrary 1,000-table windows that cut a block
    show 1.33 per 1,000, reported for information. Every run uses chunks
    of whole blocks (the launcher refuses otherwise), so every realized
    sample is a whole-block prefix.
  - **Seed audit:** the only hits for the §9 blocks outside the prereg and
    the field code are the null run's own seed (nulls.json, nulls_cpp
    nulls.json, its ledger row).
- **Schedule:** families {v3m7}, {v4m10}, {rules-bot, search-bot,
  moon-attacker} (H2 as one family, §3); a block is 9 tables (3
  homogeneous, 6 mixed). H? (early v5-M) joins only if A4 admits it.
  Schedule seed = the block seed of each use.
- **Sizes:** every run uses chunks of 9 units (one schedule block), so
  every size is a multiple of 9. The variance pilot is rounded up to
  whole blocks: **2,007 P deals, 405 L matches, 405 Z matches.** A3 is
  one chunk (9 units) of each run type.
- **Seed sub-blocks (§9), 1,000,000 wide each:**

  | block | use |
  |---|---|
  | 1,950,000,000 | null contracts (used) |
  | 1,951,000,000 | variance pilot: 8a89da90 vs v6.2, P, L, Z (data discarded after the SDs are read) |
  | 1,952,000,000 | A3 exact A/A: v6.2 vs v6.2, P, L, Z |
  | 1,953,000,000 | A5 D1: v3-m7 vs v6.2, P and L |
  | 1,954,000,000 | A5 D2: 8a89da90 vs v6.2, P, L, Z; A6 reads v6.2's arms of these L and Z runs (same seeds, paired), so A6 needs no separate run |
  | 1,955,000,000 – 1,999,999,999 | reserve, unused |

  Within a block: P chunk c plays deal seed block + c; match i plays
  match seed block + 500,000 + i.
- **A4 state draw:** fixed in scripts/mixed_field_a4.py (md5 1161f2be)
  before A3 runs. The script replays A3's three runs (P, L, Z) and checks
  the replayed chunk files byte-identical to A3's; it pools every
  non-passing decision of the test seat with at least two legal cards
  (deduplicated by run and decision key), sorts the pool by id, and draws
  5,000 states without replacement with a generator seeded
  (1,952,000,000, 0xA4). Every member's argmax is read on each drawn
  state; agreement ≥ 0.90 with any T member removes a held-out member,
  agreement ≥ 0.90 between held-out members merges them (rules-bot,
  search-bot and moon-attacker stay one family as registered), and the
  field needs at least 3 families including a non-neural one. A pool under
  5,000 states, or a replay that differs, halts A4.
- **Stage A order (user decision, 2026-12-16 02:07 PST, before A3 runs).**
  A3 and A4 run first, then the variance pilot, then A5 and A6. §11 put
  the pilot first; neither A3 (fixed at one chunk per run type) nor A4
  (which reads every member on every state, whoever is seated) depends on
  the pilot, while the pilot's spreads and costs depend on the field A4
  settles. This changes §11's order only (no instrument, band, margin,
  seed block or size rule) and is counted as Stage A's one pre-unblinding
  amendment.
  - A3 runs on the 3-family schedule above (seating does not affect an
    exact A/A test). A4 reads on A3's states as registered.
  - **If A4 admits H? (early v5-M) as a fourth family:** a block becomes
    12 tables (4 homogeneous, 8 mixed; each mixed table seats three of the
    four families, the cyclic triples twice), chunks become 12 units, and
    the pilot is rounded up to whole blocks of 12: **2,004 P deals, 408 L
    matches, 408 Z matches.** The pilot reader's chunk and size constants
    change to match and nothing else; its new md5 is added here before the
    pilot runs. G2 stays on homogeneous tables only. Seed blocks are
    unchanged.
  - If A4 admits no fourth family, the sizes above stand.
  - Pilot reader: scripts/mixed_field_pilot_sd.py (md5 ce98d626): refuses
    any run whose seeds, sizes, nets or code md5s differ from this record;
    outputs SDs, the n per guard and cost rows only, never a mean, sign or
    z. G4 is not sized by the pilot (m_C comes from A6). Superseded after
    A4 by md5 568942ee (below).
- **A3 result (2026-12-16 02:12 PST): PASS.** v6.2 vs v6.2, seed block
  1,952,000,000, one 9-unit chunk each: all 45 paired differences
  exactly 0 (P 9, L 18, Z 18), and both arms' records identical in every
  field (scripts/mixed_field_a3.py 7b303d9d; a3/a3.json 8b382f24; chunk
  files P 73ba91b7, L 9560f10d, Z 06b6e81f).
- **A4 result (2026-12-16 02:25 PST): PASS, four families.** Replay
  byte-identical in P, L and Z; pool 7,281 decisions, 5,000 drawn
  (a4/a4.json 9d5e3193, a4/states.jsonl affa9ea9). No held-out member
  reaches 0.90 with any T member (highest: v3-m7 0.512, v4-m10 0.439,
  rules-bot 0.547, search-bot 0.542, moon-attacker 0.433, early v5-M
  0.546), and no held-out pair reaches 0.90 (highest rules-bot |
  search-bot 0.817, within the registered H2 family; highest across
  families 0.509). **The field is {rules-bot, search-bot, moon-attacker},
  {v3-m7}, {v4-m10}, {early v5-M}**, so the 12-table blocks and the pilot
  sizes 2,004 P / 408 L / 408 Z above apply.
  - The driver's default seating stays the 3-family one (its md5 is
    frozen), so every run from here passes the four families explicitly
    (`--families`, recorded in each manifest).
  - **Pilot reader after A4** (user decision 2026-12-16, before the
    pilot): scripts/mixed_field_pilot_sd.py md5 568942ee. Chunk 12, sizes
    2,004 / 408 / 408, G2's n_eff = n/12; and one addition beyond the
    size change, approved by the user: it refuses a pilot whose manifest
    seats any grouping other than A4's four families. The check only
    refuses; it changes no number. A 12-unit scratch block (seed
    1,940,200,000, P and L) seated each family on exactly 9 of the 36
    opponent seats.
- **Variance pilot (2026-12-16 02:57 PST): n rule read.** 8a89da90 vs
  v6.2, seed block 1,951,000,000, the four families, P 2,004 / L 408 /
  Z 408, chunks of 12 (pilot/pilot_sd.json 3deeae0d). SDs only; no mean,
  sign or z was computed for output, and the pilot data serve no other
  purpose.

  | guard | SD per unit | n (units) |
  |---|---|---|
  | G1 points, P | 4.555 | 51,336 deals |
  | G2 points, P homogeneous: H2 | 4.916 (167 tables) | 79,716 deals |
  | G2: v3-m7 | 3.994 | 52,632 deals |
  | G2: v4-m10 | 2.614 | 22,536 deals |
  | G2: early v5-M | 3.980 | 52,260 deals |
  | G3 placement, L | 0.564 | 2,196 matches |
  | G4 shrink, L+Z | 0.824 (SD only; m_C from A6) | runs at 2,196 |
  | A6 ĝ_ref, L+Z (info) | 0.765 | |

  **Sizes from here: P 79,716 deals (set by G2's H2 family), L and Z
  2,196 matches each**, for the A5 runs and for every Stage B guard use.
  - **Cost (A7):** P 145.7 s, L 1,534.3 s, Z 1,551.5 s per 1,000 units on
    12 processes (docs/speed_ledger.md); one guard use quotes **5.11 h**,
    under the 24 h cap.
- **A5 runs (2026-12-16, mode "full speed", 16 processes, before any
  readout).** D1 v3-m7 vs v6.2 (seed block 1,953,000,000): P 79,716
  deals, L 2,196 matches. D2 8a89da90 vs v6.2 (1,954,000,000): P 79,716,
  L 2,196, Z 2,196. All chunk files complete (6,643 P and 183 L/Z chunks
  of 12). Wall times in docs/speed_ledger.md; D2, which is exactly one
  guard use for a candidate like 8a89da90, took 4.67 h.
- **A5/A6 readout script, fixed before it reads D1 or D2:**
  scripts/mixed_field_a5_a6.py md5 32a8b88f. It refuses runs whose seed
  block, sizes, chunk, nets, families or code md5s differ from this
  record; each unit is one seed and one cluster (SE = SD/√n); it applies
  §6's rules as registered: D1 z ≥ 3 worse on P and on L, else halt; D2
  on L agrees at z ≥ 1.645 for v6.2, contradicts at z ≤ −1.645, D2 on P
  reported with no band; A6 g = place(Z) − place(L) on v6.2's arm of D2,
  paired by match, m_C = ½ĝ if z(g) ≥ 2, else G4 report-only. It was
  checked only on scratch runs (seeds 1,940,100,000 and 1,940,200,000),
  against an independent numpy computation.
- **Code** (md5, first 8 hex; branch mixed-field-ports @ eaa1f2f):
  - mixed_field.py 4cffb23d; scripts/mixed_field_run.py ea53ebe0;
    scripts/mixed_field_nulls.py 550088f9; scripts/r9_preflight.py
    82da6582; hearts_env.cp313-win_amd64.pyd 829e43d3.
  - Ports: cards.py 2ca14095, rules_bot.py 8bccc190, moon_attacker.py
    5a19859d, sampler.py 9e4677d6, sim.py d0389e3a, search_bot.py
    2d2bef9a, v8math.py 08f98138, fast_rollout.py c92173ba,
    cpp/bruno_rollout.cpp 2df25520, cpp/CMakeLists.txt 94db22d0, built
    module _bruno_rollout.cp313-win_amd64.pyd 6f75b0eb.
  - Checks: scripts/hearts_bench_port_record.js e6e4bac7,
    scripts/hearts_bench_port_fidelity.py 45af9aad,
    scripts/hearts_bench_rollout_equiv.py b08369ff.
  - Each run's manifest records these md5s and the rollout path; a run
    whose code differs from this list is not a Stage A run.
- **Nets:** v6.2 d6990fa1 (reference), 8a89da90, v6.1 710c2102,
  v3-m7 2e1f46e2, v4-m10 36bba8fa, early v5-M a0331167, arm a a9653255,
  arm b 8b1d1551, shooter_agg_v1b 83788e4c, shooter_sel_v1 f5707496,
  shooter_sel_v2 0c0a26b1.

## 14. Stage A outcome (2026-12-16 13:06 PST)
Readout scripts/mixed_field_a5_a6.py (32a8b88f) on D1 and D2;
equity_data/mixed_field/a5/a5_a6.json 8ed0319e. Full write-up:
docs/mixed_eval_field_stage_a_results.md.

- A1–A4 PASS (above); A7 cost rows in docs/speed_ledger.md.
- **A5 D1: PASS.** v3-m7 worse than v6.2 by +0.869 pts/deal (z 33.1) on
  P and +0.332 placement (z 15.0) on L.
- **A5 D2: contradicts.** On L, 8a89da90 places better than v6.2 by
  0.026 (z −2.29, 95% CI −0.048 to −0.004). On P (no band), 8a89da90
  scores worse by +0.219 pts/deal (z 13.9).
- **A6: not detected.** v6.2's context gap place(Z) − place(L) = −0.015
  (z −0.97, CI −0.046 to +0.016). G4 is report-only on this field.
- **Consequence, as registered:** Stage A is not halted (D1 passed), but
  the D2 reading means the field is **not used as a guard until the user
  reviews it**. Stage B does not start before that review.

## 15. User review (2026-12-16 18:10 PST): field accepted as a guard
The user reviewed the Stage A outcome and accepted the field.
- **Basis:** the D2 contradiction is explained by a real property of
  v6.2, not by the instrument. The exploratory breakdown of D2
  (docs/mixed_eval_field_stage_a_results.md) and the moon replay on
  training-eligible opponents (docs/moon_replay_results.md) both show
  v6.2 trading points on deals without a moon for fewer moons conceded;
  the field detected that trade, which is the instrument working.
- **Effect, as registered (§7, §10):** Stage B's rules apply to the next
  ordinary-play candidate that has passed its own screen: G1, G2 and G3
  at the margins of §7 and the sizes of §13 (P 79,716 deals, L 2,196
  matches), fresh 1,000,000-wide sub-blocks from 2,000,000,000 in order
  of use, every use logged in equity_data/mixed_field/uses.jsonl. G4 is
  reported only (A6). The field is a guard beside the match gate, never
  the sole judge; the graduation path of §2 is unchanged.
- No registered rule, margin, size or seed changed in this review.
