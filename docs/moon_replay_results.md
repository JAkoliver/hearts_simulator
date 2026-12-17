# Moon replay: where v6.2's moon defense wins and loses (exploratory, 2026-12-16)

**Exploratory, not registered.** Descriptive z, no multiplicity correction,
one seed block. Run after the mixed-field Stage A readout to explain D2
(docs/mixed_eval_field_stage_a_results.md), using **training-eligible
opponents only**: the mixed-field prereg (§7) forbids using its held-out
members for anything outside a registered guard use.

## Setup
`scripts/moon_replay.py` (md5 d90e5b69; a597a42f adds `--arm-a` and
`--block` and reproduces this run's play files byte for byte), seed block 1,730,000,000 (unused
before), 9,000 deals with zero context, in 1,000 chunks of one 9-table
block schedule (3 homogeneous, 6 mixed tables).
- **Opponents:** the three shooter clones (agg_v1b, sel_v1, sel_v2) as one
  family, 8a89da90 and v6.1, each with a tau 1.0 noise variant.
- **Arms:** 8a89da90 (a) and v6.2 (b) in the same seat of the same deals,
  common random numbers.
- **Play:** at every test-seat play decision the replay records v6.2's
  routing (tier 0 = default net 8a89da90, tier 1 = router net, tier 2 =
  specialist), the router's moon probability pmax, and the card
  8a89da90 would have played. A replica of v6.2's router must give the
  card v6.2 played at every decision (it did, 117,000 decisions).
- **A, preventability:** in every deal where an opponent shot the moon,
  each test-seat decision with two or more legal cards is replayed with
  every other legal card, the rest of the deal played by the same
  policies and noise.
- **B, intervention value:** every decision where v6.2's router net or
  specialist played a different card from 8a89da90 ("intervention") is
  replayed with 8a89da90's card. Value = points with 8a89da90's card −
  points with v6.2's card; positive means the intervention saved points.
- Every 10th deal is replayed unforced and must equal its stored trace
  (all passed). Output: equity_data/moon_replay/report.json (md5
  47a62ca2).

## The D2 trade-off reproduces
Differences are 8a89da90 − v6.2 in test-seat points; lower is better.

| | value | z |
|---|---|---|
| All deals (9,000) | +0.385 pts/deal | 5.8 |
| Deals with a moon in either arm (1,059) | +5.00 | 9.7 |
| Deals with no moon in either arm (7,941) | **−0.230** | −9.4 |
| Opponent moon rate | 9.72% vs 7.04% (−28%) | |

Almost all of it is on mixed tables (+0.616, z 6.6; moons 13.2% vs 9.3%).
Homogeneous tables are within noise.

## What v6.2's interventions are worth
13,882 interventions (11.9% of v6.2's play decisions; tier 1 plays 9.0% of
decisions, tier 2 15.2%). Mean value +0.235 per intervention (z 3.9). The
outcome classes add up exactly:

| intervention outcome | n | value each | total pts |
|---|---|---|---|
| Stopped a moon 8a89da90's card concedes | 706 | +23.06 | +16,278 |
| **Caused a moon 8a89da90's card stops** | **414** | **−24.39** | **−10,099** |
| No moon either way | 10,415 | −0.28 | −2,911 |
| Opponent moon either way | 2,347 | 0 | 0 |

- On no-moon deals the cost per intervention is flat at about −0.38 to
  −0.41 for every pmax bin from 0.17 up (z −8.5 to −2.7); 0.10–0.17 costs
  −0.06 (z −1.4).
- **Tier 1 (router net, 0.10 < pmax ≤ 0.17): −0.12 per intervention
  (z −1.3).** Tier 2 (specialist): +0.39 (z 5.1).
- The band v6.2 added to tier 2 (pmax 0.17–0.26): +0.12 (z 1.1).
- By trick: 0–2 −0.15, 3–5 +0.09, 6–8 +0.25, 9–12 +0.65 (z 4.7).

## Could the conceded moons have been stopped?
"Spotted" = the router's pmax was above 0.10 at that decision. A stopping
card = an alternative after which no one shoots.

| conceded moon | 8a89da90 | v6.2 |
|---|---|---|
| Spotted before a stopping card, wrong card played | 625 (71%) | **484 (76%)** |
| Spotted only after the last stopping card | 184 | 116 |
| The test seat could not stop it | 66 | 34 |
| Never spotted | 0 | 0 |

The last stopping card falls most often in tricks 6–8.

## Reading
- **Detection is not the bottleneck; the card after detection is.** No
  conceded moon went unspotted, and in three quarters of v6.2's a
  stopping card was legal after the router fired.
- **The specialist both stops and causes moons** (706 against 414) and
  pays about 0.4 pts on every false alarm. Tier 1 adds nothing measurable
  here.
- This field contains the shooters the specialist was trained against,
  so it is likely its best case; D2's held-out field fits the same
  picture with a smaller net gain.

## Caveats
- Single-decision counterfactuals with the rest of the deal played by the
  fixed policies; they say what one card changes, not what a better
  policy would reach.
- Deal points only (zero context). Stopping a moon by taking points can
  cost placement against the other opponents, which deal points ignore.
- Training-eligible opponents only; one seed block.

## Cost-aware re-read: what stopping would have cost
`scripts/moon_replay_cost.py` (md5 306c69c0) reads the
same cf files: for every conceded moon, the cheapest stopping card at a
spotted decision, in test-seat deal points. Conceding costs 26.
Output equity_data/moon_replay/cost.json (md5 0163165d).

| | 8a89da90 | v6.2 |
|---|---|---|
| Conceded moons stoppable after spotting | 625 of 875 | 484 of 634 |
| Cheapest spotted stop costs 0 pts | 352 (56%) | 260 (54%) |
| ... costs 1–3 pts | 214 | 168 |
| ... costs 4 or more | 59 | 56 |
| Mean cost of the cheapest spotted stop | 1.32 | 1.66 |
| Spotted decisions with a stop, per moon (mean) | 2.8 | 3.1 |
| ... of which cost 3 pts or less | 2.4 | 2.7 |
| Cheapest stop falls at tier 1 (pmax 0.10–0.17) | 346 (55%) | 270 (56%) |
| A moon net overrode a stopping champion card | n/a | 233 (37% of conceded) |
| Ceiling if the cheapest spotted stop were played | 1.71 pts/deal | 1.31 pts/deal |

- **The missed stops are cheap.** For 88% of v6.2's stoppable moons a
  card costing at most 3 points would have stopped it, usually at two or
  more separate decisions.
- **They come early and at low threat.** The cheapest stop falls in
  tricks 3–6 most often, at median pmax 0.157, inside tier 1's band:
  where the router net plays and where B measured no value.
- **In 233 of v6.2's 634 conceded moons, a moon net replaced a champion
  card that would have stopped it.**
- **Kind of card:** a different card of the same suit (lower 149, higher
  119 for v6.2) more often than a suit change; the queen of spades almost
  never.
- **The ceiling is not reachable as stated.** It is measured on deals
  known in hindsight to end in a moon. Playing "stopping" cards whenever
  the router fires would also pay on false alarms, which is what costs
  v6.2 0.23 pts/deal on no-moon deals; this data cannot price that.

## C: the moon-defense position set (a fast screen)
`scripts/moon_defense_set.py` turns this replay into a fixed set of
positions that any net can be run through in minutes.
- **Stop set (1,109):** one position per conceded moon that was
  stoppable after the router fired (625 from 8a89da90's deals, 484 from
  v6.2's), at the first such decision.
- **False-alarm set (2,000):** deals where nobody shot in either arm;
  one position per (deal, arm) at the first router-fired decision, a
  seeded draw of 1,000 per arm from 5,211 / 5,207.
- From each position the evaluated net takes over the test seat and plays
  to the end of the deal; opponents, noise and seeds are unchanged.
- Set md5 1596efbb (manifest in equity_data/moon_defense_set/).
- **Null contract PASS:** 8a89da90 and v6.2 each reproduce the replay's
  recorded outcome on every one of their own positions (1,625 / 1,484).

Each net concedes every moon on its own stop positions by construction,
so only paired differences against a reference on the same positions
mean anything (`compare`). First reading, v6.2 − 8a89da90:

| set | points | opponent moons | first card differs |
|---|---|---|---|
| stop (1,109) | −3.72 (z −7.9) | −0.170 (z −8.7) | 614 |
| false alarm (2,000) | **+0.40 (z +6.3)** | 0 | 800 |

The set reproduces the trade-off in minutes: v6.2 stops more moons from
threatened positions and pays about 0.4 points from false alarms. On
v6.2's own conceded positions, 8a89da90 playing on would have stopped
32% of the moons.
