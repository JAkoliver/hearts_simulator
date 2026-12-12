# Model card — v6.2 gated ensemble champion (milestone 1797095013, md5 d6990fa1)

Promoted 2026-12-12 (8th match-era promotion; third ensemble). One
882-input TorchScript-able module (`HeartsHybrid`, hearts_net.py, gate
`moonhead2:0.1:0.17`). It is the v6.1 module (710c2102) with ONE number
changed: the router confidence above which the tier-2 specialist plays
is 0.17 instead of 0.26. Same three frozen nets, same forwards, same
serving cost:

| component | file (frozen) | md5 | role |
|---|---|---|---|
| default | Hall_of_Fame/hearts_model_milestone_1785322724.pth (v5 champion, 7.6M) | 8a89da90 | plays every decision the router does not hand off (~95%) |
| tier-1 specialist AND router | v6_stage3/arma_lr1e-4.ep3.pth (v6 arm a, 19.37M, obs v2) | a9653255 | its aux moon head is the router; it plays when 0.10 < p ≤ 0.17 |
| tier-2 specialist | equity_data/exploiter_r9/B1/specialist_B1_end.pth (arm a further trained inside the ensemble, league round 9 cell B1) | 50492c6d | plays when p > 0.17 — the top half of gated decisions, ~2.3% of all |

p = the router's maximum opponent moon probability, conjoined with an
opponent moon-alive flag (public information only; no points term).
Inputs: obs v2 (882 dims). Outputs: masked policy logits + value
(belief via forward_all from the default net). The gate has no
passing-phase guard; routing during the pass is rare, not impossible
(router above 0.10 on ~0.4% of holdout pass states, max 0.155, so
below the 0.17 tier-2 line there; docs/gated_ensemble_program.md §7,
next step 1).

Training: none new in this round. The tier-2 specialist is v6 arm a
trained by PPO inside the ensemble against moon-shooting attackers
(docs/exploiter_league_r9_prereg.md, cell B, run 1; see the v6.1 card).
The 0.17 threshold is one of three arms fixed in advance by round 11's
outcome-blind exposure census (docs/exploiter_league_r11_prereg.md);
round 11 picked 0.26 as the cheapest eligible arm, and round 13
measured this runner-up directly.

Registered evaluation vs v6.1 710c2102
(docs/exploiter_league_r13_results.md):
- Match non-inferiority n=6,400 mixed anchors: Δplace +0.0025 (SE
  0.0032, UB95 +0.0078 vs bar +0.030); win rate 51.14% vs 51.31% (LB95
  −0.005 vs bar −0.025); Δscore +0.07/match.
- SEL search-shooter defense gate, one pooled test n=512: −0.266 moons
  conceded/match (SE 0.052, p=2.2×10⁻⁷); 1.512 → 1.246 (18% fewer).
  Parts: round-11 shards 1.500 → 1.328 (n=256); fresh shards 1.523 →
  1.164 (n=256). Descriptive, same 320 matches: v5 champion 2.544 →
  1.328 (−1.22, SE 0.07).
- Guard: promotion is raw-only; the served search substrate stays
  3a2abd36 / efdfee07, verified unchanged; the three component state
  dicts are tensor-equal to their source files.

External check (not registered; docs/external_moon_check_bruno_bench.md):
on Bruno Tourwé's independent bench, whose v5 and v6.1 figures were
reproduced exactly, his scripted always-shoot attacker succeeds on 165 /
1,000 deals against three v6.2s vs 205 against v6.1 (paired, p=9.4e-6)
— the gain transfers to a second attacker family, though 16.5% is still
above his rules bot and xinxin.

Lineage of the number: v5 → v6 cut moons conceded by 29%; v6 → v6.1 by
a further 17%; v6.1 → v6.2 by a further 18% (about half the raw v5
rate on the same matches), with ordinary play statistically
indistinguishable at every step.

Limits, honestly: the registered defense was measured against ONE
attacker family (the search shooter + its clones; the external check
above adds a scripted always-shoot bot, unregistered); no claim about human attackers; one
specialist training seed; this was the third battery on the B1
specialist family (r10 failed NI by 0.002 placement, r11 and r13
passed; disclosed before each run); the two gate parts differ (−0.17
vs −0.36, within sampling noise for n=256 each) — the claim is the
pooled number. Weights: models-v1 release assets
`hearts_ensemble_d6990fa1.pth` (checkpoint) and
`hearts_ensemble_d6990fa1_882trace.pt` (served-form trace, md5
228c8f35), with ENSEMBLE_V6_2_MD5SUMS / _SHA256SUMS alongside; never
tracked in git.
