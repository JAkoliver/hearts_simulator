# Information carrier check — results (2026-12-13)

Prereg: docs/information_carrier_check_prereg.md, signed 2026-12-13
13:34 PST; freeze record §8 written 13:38 before any Δ or I was
computed. Script carrier_check.py (md5 5b523c24). Null contracts
(equity_data/carrier_check/nulls.json, md5 684ea7b5) all passed. Readout:
equity_data/carrier_check/readout.json (md5 4480e5bc), one run, 2.7 s.

**Registered outcome: R1 on both hot bins.** On leads and on Q♠-in-hand
states, the student given the obs-v2 features (arm b) picks cards the
judge rates above the champion's, and arm b beats its obs-v1 twin
(arm c) there. The effects are small: about a quarter of the
champion's judged loss at leads and a fifth at Q♠-in-hand. Read them
with the confounds below, above all the architecture difference
between b and c.

> **Follow-up (2026-12-13, league r14):** the routing trial this result
> pointed to failed in match play. v6.2 with ordinary leads routed to
> arm b scored +0.188 points per deal *worse* than v6.2 (z +3.72,
> n = 10,000 neutral raw deals), and routing to arm a scored +0.054
> (z +1.10). The judge's lead preference did not carry into deal points.
> Treat this judge's single-decision rankings as unvalidated for match
> strength. See docs/lead_routing_r14_results.md.

## The numbers
Equity per decision; Q̄ = mean of the two judge seeds; SEs clustered by
match (384 clusters). Δ_x = Q̄(student's card) − Q̄(champion's card);
I = Δ_b − Δ_c.

| bin | n | Δ_a | Δ_b | Δ_c | I = b − c |
|---|---|---|---|---|---|
| D (all) | 10,234 | +0.00068 (SE 0.00021) | +0.00074 (0.00019) | +0.00002 (0.00015) | +0.00072 (0.00018) |
| **LEAD** | 2,760 | +0.00153 (0.00062) | **+0.00198 (0.00054)** | −0.00022 (0.00042) | **+0.00219 (0.00058)** |
| **QS-HAND** | 1,608 | +0.00137 (0.00094) | **+0.00174 (0.00077)** | −0.00004 (0.00057) | **+0.00178 (0.00078)** |
| REST (LEAD) | 7,474 | +0.00037 (0.00017) | +0.00028 (0.00016) | +0.00011 (0.00015) | +0.00017 (0.00009) |
| REST (QS-HAND) | 8,626 | +0.00055 (0.00017) | +0.00055 (0.00016) | +0.00003 (0.00015) | +0.00052 (0.00014) |

The students pick the champion's card on only 52–59% of these states,
and b and c pick the same card on 62–73%. LEAD ∩ QS-HAND = 610 states.

**Primary tests** (Holm, one-sided, family-wise α = 0.05):

| family | test | p | rejects |
|---|---|---|---|
| carrier | Δ_b > 0 on LEAD | 0.00014 | yes |
| carrier | Δ_a > 0 on LEAD | 0.0065 | yes |
| carrier | Δ_b > 0 on QS-HAND | 0.012 | yes |
| carrier | Δ_a > 0 on QS-HAND | 0.073 | no |
| information | I > 0 on LEAD | 0.00008 | yes |
| information | I > 0 on QS-HAND | 0.011 | yes |

Per §4, a bin where a carrier test and the information test both
reject reads **R1**. That holds on both bins: on LEAD through arms a
and b, on QS-HAND through arm b only.

**Specificity** (informs only; bin − REST, match-cluster bootstrap,
2,000 resamples):
- LEAD: I +0.00202, 95% CI [+0.00093, +0.00321]. The information
  matters more at leads than elsewhere.
- QS-HAND: I +0.00126, 95% CI [−0.00019, +0.00298]. Not separable from
  the rest. I is also positive in REST(QS-HAND): +0.00052, z 3.8.
- Arm c's Δ is about zero everywhere: −0.00022 to +0.00011, no |z|
  above 0.8.

**Robustness** (disclosed): re-quantising the input to the bank's u8
encoding changes 1 argmax in 10,234 for each of b and c.

## Scale
T0 measured the champion's judged loss to the search's own best card
as 0.00761 per decision at leads and 0.00958 at Q♠-in-hand (cross-fitted
L). Arm b's gain over the champion recovers about 26% of the first and
18% of the second. Over all D states arm b gains +0.00074 per decision,
19% of T0's headline +0.00384.

## What this does and doesn't show
- **The b − c contrast is not purely the features.** The draft called
  b and c "same recipe", and the freeze record does not correct this.
  Arm b is a HeartsNetV6 at v5-M size (seat tokens, moon and points aux
  heads, 7.44M parameters). Arm c is a HeartsNetV5 on obs v1 (7.59M,
  no aux heads). Teacher, data, seed, lr grid and parameter count
  match, but the architecture and aux losses differ (the v6 Stage-3
  design called c the "data control" and b the "structure control").
  So I > 0 says "obs v2 plus the v6 structure beats obs v1 plus the v5
  structure, by this judge, on these bins". It does not isolate the
  information from the structure that reads it. The two cannot be
  separated with existing nets.
- **Arm c's frozen snapshot was out of the entropy band** (ep2, like
  every arm c snapshot: v6_stage3/armc_lr3e-4.json). Arm b's was in
  band. That is the Stage-3 freeze as recorded, not chosen here.
- **It is the judge's opinion.** All three students and the champion's
  lineage were distilled from the judge's family. Δ_a and Δ_b may be
  partly imitation of the judge. Arm c had the same teacher, and its
  Δ ≈ 0 suggests imitation alone does not produce a gain here.
- **Single seeds**, as signed.
- **Match play disagrees overall.** Every student is 0.6–0.8 points
  per deal behind the champion in Stage-3 match play. A ~0.002
  equity-per-decision gain on a fifth to a quarter of decisions is
  small beside that. Routing these bins to arm b changes the states
  that follow, and only match play can price it.

## What this routes to (§4, R1)
The prereg's next step for an R1 bin is a **specialist/router prereg
for that domain, judged by match play** (non-inferiority plus
strength), never by this judge alone. The concrete candidate is the
v6.2 ensemble with LEAD decisions (and possibly Q♠-in-hand decisions)
routed to arm b, gated against v6.2. LEAD has the stronger case on
every count: larger effect, arm a also clears there, and specificity
holds. The b/c architecture confound does not block a routing trial,
because routing uses arm b as it is. It does mean "information" is
the wrong name for what a win would show.

Not run, not drafted. The user chooses whether to draft that prereg.
