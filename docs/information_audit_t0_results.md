# T0 information audit — results (written 2026-12-13)

Prereg: docs/information_audit_t0_prereg.md (signed 2026-12-12; O3
threshold 0.001 equity per decision; Part A freeze §9, Part B freeze
§10, both written before any of their data was scored). Champion
audited: 8a89da90, the net that plays ~95% of the served v6.2
ensemble's decisions. Judge: the served match-aware flat searcher
(3a2abd36 + efdfee07) at K = 256. No battery was run; nothing served
changes; the champion of record remains v6.2 (d6990fa1).

**Registered outcome: O1 (information candidate)**, carried by two hot
bins whose linked probes were not "decoded". The note §10 recorded
before scoring applies to both, and is set out under Part C below.

## Part A — search-judged loss map of ordinary play

48 units × 8 matches of v6.1-trace self-play (seed block 900,000,000 +
u·8,000), every eligible decision judged with probability 1/16, each at
K = 256 with two independent seeds. 10,875 judged states: **10,234 D**
(gate_lo off; the headline stratum, ≥ 10,000 so the extension rule did
not fire) and 641 G. Run in two sittings (one user pause after unit 28,
no data lost); all 48 units exited cleanly.

| stratum | n (matches) | cross-fitted loss L, equity/decision | SE (by match) | UB95 | confirmed-loss rate | argmax disagreement |
|---|---|---|---|---|---|---|
| **D (headline H)** | 10,234 (384) | **+0.00384** | 0.00025 | 0.00432 | 10.7% | 57.5% |
| G (reported apart) | 641 (291) | +0.00371 | 0.00054 | 0.00477 | 8.3% | 60.7% |

UB95(H) is 4.3× the O3 threshold, so the audit is **not flat**. For
scale only: round 12′ measured +0.0052 per GATED state for the
searcher's own argmax.

**Hot bins** (concentration ≥ 1.5, ≥ 10% of D loss, mean > 2 SE):

| bin | share of decisions | share of loss | concentration | mean L (SE) | confirmed |
|---|---|---|---|---|---|
| position in trick = **lead** | 27.0% | 53.4% | **1.98** | 0.0076 (0.0006) | 19.6% |
| following vs discarding = lead (n/a) | the same 2,760 states | | | | |
| Q♠ status = **in own hand** | 15.7% | 39.2% | **2.50** | 0.0096 (0.0010) | 16.9% |

Nearest misses: trick 5–8 (1.35) and ≥ 5 legal moves (1.35). Lowest
concentrations: trick 1 (0.32), 2 legal moves (0.39), discarding
(0.53), 2nd seat (0.56). The loss sits where the decision is free —
what to lead, when to shed Q♠, many legal moves — and is below average
when following suit or discarding. Bins are margins of correlated axes;
nothing here is causal (§6).

Verdict: equity_data/t0_audit/partA_readout.json (t0_audit.py
ada3b838).

## Part B — decodability probes on the frozen champion

v6 bank play records, split by match with the bank's own holdout rule:
200,000 train / **67,938 holdout** records (123 matches — the same rows
as round 5's holdout). Representation: the global token after
final_norm. Primary = linear probe; the MLP column reads "decodable but
not linearly" and never sets the band; the raw-556 column is the input
baseline. Holdout metrics:

| # | feature | primary (linear, global token) | MLP | raw 556 linear | band |
|---|---|---|---|---|---|
| B1 | points each opponent has taken (3) | R² **0.522** | 0.827 | 0.376 | **absent** |
| B2 | each opponent's revealed void, relative seats (12) | AUC 0.962 | 0.989 | 0.990 | decoded |
| B3 | moon-alive per opponent (3) | AUC 0.992 | 0.997 | 0.983 | decoded |
| B4 | Q♠ status, 5-way (majority 0.590) | acc **0.924** | 0.978 | 0.809 | **partial** |
| B5 | trick winner so far, 3-way (n = 51,310; majority 0.517) / points on the table | acc **0.771** / R² 0.790 | 0.804 / 0.971 | 0.800 / 1.000 | **absent** (weaker part) |
| B6 | points left / tricks left | R² 0.979 / 0.969 | 0.997 / 0.994 | 1.000 / 1.000 | decoded |

Side figure (never banded): void from the TRUE hidden hands, AUC 0.867
(raw 0.891) — a belief quantity whose ceiling sits below the bands.

Within B1 the champion reads its OWN points well (R² 0.901, round 5's
4-seat form) and each opponent's at 0.49–0.59. The raw input carries
points only in absolute seats, which a linear read cannot rotate (0.38).

**Round-5 replication** (§4: reported side by side, a band
disagreement reported, not resolved) — all three land in round 5's
band:

| probe | round 5 (2026-08-17) | this audit |
|---|---|---|
| B1, 4-seat form, R² | 0.624 | 0.617 |
| B3, 4-seat, conditional on points taken, AUC | 0.975 | 0.975 |
| B4, 5-way accuracy | 0.932 | 0.924 |

Verdict: equity_data/t0_audit/partB_readout.json (t0_probes.py
11cd494d). Run time 70 s.

## Part C — the reading

Mechanical, per §5 and the §10 link table:

| hot bin | linked feature | band | contributes |
|---|---|---|---|
| position = lead | B5 | absent | **O1** |
| following vs discarding = lead (n/a) | B2 | decoded | O2 |
| Q♠ in own hand | B4 | partial | **O1** |

A hot bin linked to a non-decoded feature exists → **O1**.

The note recorded in §10 before scoring, set beside the reading and not
overriding it: at the hot bins' own states the linked features carry
little.
- **Lead → B5.** At a lead the current trick is empty; B5 has nothing
  to describe there. B5 is also "absent" only to a linear reader of the
  global token: points on the table are exactly linear in the input
  (R² 1.000) and the MLP reads them at 0.971; the trick winner is a
  nonlinear function (highest card of the led suit) that the raw linear
  baseline gets only to 0.800 as well.
- **Q♠ in own hand → B4.** When Q♠ is in one's own hand its location is
  in the input. B4 misses "decoded" on where a CAPTURED Q♠ went, and
  the MLP reads it at 0.978.

The one gap that stands on its own is **B1**: the champion has a poor
linear read of each opponent's points this deal, as round 5 found. No
hot bin is linked to it.

So the registered outcome is O1, and the evidence that these two bins'
losses are about missing information is weak. The equally consistent
reading is lookahead: the facts are present and the planning on them
(which card to lead, when to shed Q♠) is what the judge disagrees with.
Part B cannot separate the two.

## What this routes to

§5's O1 route: each hot bin becomes a candidate domain for the
gated-ensemble route (program §4.3), ranked by loss share (lead 53%,
Q♠-in-hand 39%). The next step is a **T1-style check under its own
prereg**: does an existing obs-v2 student that carries the features
explicitly (arm a a9653255, or arm b) beat the champion on these bins
by the same judge? That test also answers the doubt above. If students
that are handed the information do no better on these bins, the loss is
lookahead, not information, and the information route closes. If they
do better, the O1 reading stands. The alternative §5 names (joint
adapter + anchored trunk fine-tune) is the user's choice. Additive
adapters on 8a89da90 stay closed.

## Limits

- L is headroom by THIS judge (flat search, champion rollouts), not a
  strength claim. It is known to be wrong on passes and blind to a
  deliberate shooter (§6).
- Part A states are v6.1 self-play; Part B states are the teacher bank.
  The two parts describe different state distributions.
- Linear probes can understate what a net uses; the MLP column is
  reported for that reason and never sets a band.
- Cross-deal opponent memory cannot be valued by this judge.
