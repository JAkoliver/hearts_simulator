# Mixed evaluation field — pre-registration (SIGNED 2026-12-15 00:57 PST)

Drafted 2026-12-15 from docs/mixed_eval_field_sketch.md and the user's
decisions of 2026-12-14/15. Signed 2026-12-15 00:57 PST (see Signature).
Nothing was built or run before signing.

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
