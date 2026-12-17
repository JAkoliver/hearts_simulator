# League round 15: tier-1 router band, results

Pre-registration: docs/router_band_r15_prereg.md (signed 2026-12-16,
frozen in 907fd03). Verdict file: equity_data/verdicts/r15_stage1_screen.json.
Run log: equity_data/r15/stage1.log. Durations: docs/speed_ledger.md
(2026-12-17 row).

## Verdict: the screen closes the round (§4, "None eligible")

Neither candidate met S. No battery runs. v6.2 stays champion. Per §9.4,
B (a shooter-aware oracle for the specialist) is **not** lined up by this
round.

## Screen table (registered rows)

Points are taken by the module's seat (lower is better); Δ = candidate −
v6.2 on the same deals, blocks 1,732,000,000 and 1,733,000,000, the moon
replay's training-eligible field. The v6.2 arm was identical deal for
deal across both candidates (CRN check passed).

| candidate | gate | Δ pts/deal (n = 18,000) | z | S (z ≤ −1.645) | Δ moons/match vs sel_v2 | vs sel_v1 | D (≤ +0.10) | eligible |
|---|---|---|---|---|---|---|---|---|
| R0 | moonhead2:0.17:0.17 (tier 1 off) | −0.0014 ± 0.0274 | −0.05 | no | +0.038 ± 0.022 | +0.031 ± 0.022 | yes | no |
| R50 | moonhead2:0.13:0.17 (upper half of band kept) | −0.0243 ± 0.0205 | −1.19 | no | +0.032 ± 0.017 | +0.023 ± 0.018 | yes | no |

Paired R50 − R0: −0.0229 ± 0.0200 (z −1.14); selection was moot.

## Report-only rows (never enter eligibility or selection)

| row | R0 − v6.2 | R50 − v6.2 |
|---|---|---|
| opponent moon rate (cand vs v6.2 0.0704) | 0.0717 | 0.0703 |
| points, deals with no moon in either arm | −0.025 ± 0.013 (z −1.90; n 16,501) | −0.017 ± 0.010 (z −1.68; n 16,591) |
| points, homogeneous champion tables (n 2,000) | −0.067 ± 0.048 | −0.030 ± 0.041 |
| points, homogeneous shooter tables (n 2,000) | −0.033 ± 0.063 | −0.057 ± 0.048 |
| points, homogeneous v6.1 tables (n 2,000) | −0.014 ± 0.055 | −0.035 ± 0.049 |
| points, mixed tables (n 12,000) | +0.017 ± 0.038 | −0.016 ± 0.028 |
| C stop positions, points (n 1,109) | −1.39 ± 0.27 | −0.71 ± 0.19 |
| C stop positions, opponent moons | −0.054 ± 0.011 | −0.026 ± 0.008 |
| C false-alarm positions, points (n 2,000) | +0.02 ± 0.06 | +0.05 ± 0.05 |
| C false-alarm positions, opponent moons | +0.0025 ± 0.0011 | +0.0020 ± 0.0010 |

## What the result is allowed to mean (§6)

At this precision, removing tier-1 interventions (all of them, or the
lower half) does not show up as points on the moon-heavy field. Tier 1
stays; the replay's −0.12 per tier-1 intervention (z −1.3) was noise or
does not add up to a whole-gate effect. No claim about human opponents.

## Exploratory notes (not registered, no claim)

- Both no-moon rows lean the candidate's way (z −1.9, −1.7), and the
  overall rows sit near zero: removing tier 1 may save a little on quiet
  deals and give it back on moon deals. Neither part is a registered
  test, and the two are not independent of how deals split.
- The C stop rows favour the candidates strongly, but the set was built
  from positions where v6.2 or 8a89da90 conceded a moon, so v6.2 is
  selected to look bad there; it says nothing about the field.
