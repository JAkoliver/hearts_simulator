# Mixed evaluation field — design sketch (DRAFT, not a prereg)

Drafted 2026-12-14. This is a sketch for discussion: no instrument is
built and nothing has been run. If adopted, it becomes a prereg of its
own, with null contracts and a validation stage, before any gate uses it.

(Note added 2026-12-16: the field was adopted as
docs/mixed_eval_field_prereg.md. Its rules-bot, search-bot and
moon-attacker are our ports of Bruno Tourwé's bots from
[hearts-bench-findings](https://github.com/brunotourwe/hearts-bench-findings),
not affiliated with or endorsed by him; any bugs are ours, and results
from them are our measurements, not his bench's. Our search-bot
runs without his 900 ms deadline, so its figures are not directly
comparable with his. See third_party/hearts_bench_ports/README.md.)

## 1. The problem it solves
Almost every strength number this project gates on comes from one
opponent family:
- **Neutral raw:** the candidate against 3 × v3-m7.
- **Match gates:** candidates against the champion's own lineage.
- **The search judge:** rolls out with champion-like play.

The judge calibration check (docs/judge_calibration_results.md, R-B)
showed the cost. The judge's preferences save points against
champion-like play and not against v6.2-plus-anchors. A gain measured
against one field is a claim about that field.

So the main net may be improving at beating itself, while staying no
better against opponents it has never seen. Humans are such opponents.
That fits:
- the long run of null or field-specific results since 8a89da90;
- your own result: you beat the search player playing solid and lost
  playing greedy.

The field split diagnostic (docs/field_split_prereg.md) tests part of
this first.

## 2. What the field is for
1. **A held-out robustness gate** for any change to ordinary play: does
   a candidate's gain over v6.2 hold across opponent styles it was not
   trained against?
2. **The evaluation side of a league program** for the main net (PPO
   against a mixed training pool, the "idea 1" route). The training pool
   and the held-out field must be disjoint, and the split is fixed before
   any training.

It is not meant to replace the match gate against the champion. It sits
beside it.

## 3. Candidate members
Selection principle: **behavioural diversity, not strength.** Each member
should be a distinct way of playing that a strong player must handle.

| family | members (existing assets) | style it stands for | notes |
|---|---|---|---|
| old Perilune nets | v3-m7 anchor (legacy_v3_pass238), v4-m10 (hearts_ai_grandmaster_v4m10.pt), early v5-M (Hall_of_Fame 1784120250) | weaker, older, more naive nets | v3-m7 is today's only neutral field |
| current lineage | 8a89da90 alone (no ensemble), v6.1 (710c2102) | champion-like | the "self" family; training pool, not held out |
| v6 students | arm a (a9653255), arm b (8b1d1551) | same teacher, different inputs | close relatives, low diversity; probably training pool |
| moon-seekers | shooter_agg_v1b, shooter_sel_v1, shooter_sel_v2 | aggressive and selective shooters | the league's attackers; can be held out |
| scripted bots (Bruno's bench, MIT) | rules-bot, search-bot, moon-attacker | non-neural, hand-written styles | the most different from anything we train; best held-out candidates |
| noisy variants | any net above sampled at temperature τ ∈ {0.5, 1.0} | erratic, weaker players | cheap diversity; a rough stand-in for casual humans |

Excluded:
- **Bruno's cheat bots** (`wantsFill`): they see hidden hands. They could
  serve as a separate stress test, not a field member.
- **xinxin:** out of this instance's scope. Any use goes through whoever
  owns that work.
- **Human-behaviour clones trained on site logs:** these involve player
  data. Out of scope unless you decide otherwise, and they would stay
  private under the repo-tier rules.

## 4. Table design
- **Seating.** The candidate takes one seat, rotating. The other three
  seats are drawn from the held-out pool by a fixed, seeded schedule.
  - About 1/3 of tables are homogeneous (three of one member) and 2/3 are
    mixed, so per-member effects and mixed-table effects are both
    estimable.
  - The schedule is stratified so every member sits equally often.
- **Pairing.** The candidate and the reference (v6.2) play identical
  deals against identical opponent draws (common random numbers), with
  seat rotation. This is the neutral-raw pairing, extended to the mix.
- **Objective.** Two versions; which one gates is a decision below.
  - Deal points with zero context, like today's neutral raw.
  - Matches to 100 with the true context, scored as placement, like
    today's match gate. Match-aware nets need this to be judged fairly;
    the field split's S reading would make it essential.
- **Metrics.**
  - Primary (proposed): mean paired Δ over the whole field.
  - Robustness secondary: the **worst member's** Δ, with its CI. A
    candidate that gains on average while losing badly to one style is
    flagged.
  - Also: per-member Δ, and moons conceded per member.

## 5. Validation before the field gates anything
A short instrument study of its own, registered and run before first use:
- **A/A:** v6.2 against itself through the field; Δ is about 0 within
  its SE.
- **Discrimination:** the field reproduces known orderings with the
  expected sign, e.g. v5-M < 8a89da90, and v6.1 ≈ v6.2 on points.
- **Diversity:** pairwise argmax disagreement between members on a fixed
  state set. Members that agree with another member on > ~90% add little
  and are merged or dropped.
- **Bridging:** the scripted bots run in Node.
  - Option 1: play inside Bruno's referee with Perilune as an engine.
    This path already works for the moon test (scripts/perilune_bench_engine.py),
    but costs one torch process per engine seat, about 1.15 GB each.
  - Option 2: port the rule logic into a Python or C++ member.
  - Either way, a legality and replay cross-check as in the bench work.
- **Cost:** a measured ledger row per 1,000 deals of the chosen
  configuration, before any n is set.

## 6. Decisions for you before a prereg
**Decided 2026-12-14 (the user):**
- Every member runs in our own harness. Bruno's scripted bots are
  ported, not run in his referee; the port gets its own fidelity check
  against his referee.
- The mixed field prereg waits until the field split diagnostic has
  read.

**Decided 2026-12-15 (the user):** guard beside the match gate (with a
path to co-primary; co-primary in a league PPO program); points primary
with placement a required guard and a match-awareness (context-gap)
guard; the revised held-out split. Superseded by the draft prereg,
docs/mixed_eval_field_prereg.md, which also corrects the split (v4-m10
is a match-gate anchor; Bruno's three bots share one core).

Formerly open:
1. **Gating role:** a held-out *guard* next to the champion match gate,
   or the primary strength gate?
2. **Objective:** deal points (zero context), match placement, or both.
   I lean to both, with placement primary if the field split reads S.
3. **Held-out list:** which families are never trained against. The
   proposal is scripted bots + shooters + noisy variants held out; old
   nets + current lineage + v6 students as the training pool.

## 7. Relation to the field split diagnostic
- **Reading O (opponents):** this field becomes the next program's
  foundation, followed by league PPO for the main net against the
  training pool.
- **Reading S (seat):** the field still helps, but the first fix is
  match-context-aware screening. The field's objective should then be
  placement in matches.
- **Z or N:** the field remains useful as a held-out guard. Its urgency
  drops.
