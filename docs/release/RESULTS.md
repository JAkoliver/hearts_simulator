# RESULTS — every major measured claim

> STATUS: DRAFT - not yet released; project ongoing.

Conventions: per-deal deltas are points/deal, candidate minus
comparator on paired deals — NEGATIVE is better (fewer points is good
in Hearts). Placement deltas likewise negative-is-better. SE = standard
error of the paired mean. Claims discipline per docs/RELEASE_PLAN.md
sec. 4.5: measured claims only; user calibration matches are n=1
anecdotes and labeled so. Anything lacking a located primary source is
marked [NEEDS CITATION] rather than guessed.

## Architecture and per-deal era

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| v5-M (7.6M card-token transformer, distilled) beats v4-m10 baseline, raw gate | **-1.233** pts/deal | n=[NEEDS CITATION: gate n not in commit body; t=-9.27] | t=-9.27, p<1e-6 | 07-15 | commit a4136b5 |
| Same result is >3x best MLP candidate (B2 -0.388) at half B2's params | -1.233 vs -0.388 | — | — | 07-15 | a4136b5 |
| v5-S (1.9M) ties fully-PPO-trained v4 baseline from distillation alone | +0.058 (tie) | — | — | 07-15 | a4136b5 |
| v5-M searched play ties the v4 teacher | -0.099 | n=1000 | ±0.526 | 07-15 | 293c0fd |
| First PPO promotion on v5 (weak gate) | -0.712 | n=600 | p=0.016 | 07-15 | docs/ppo_v5_round2_findings.md |
| Re-gate of that promotion at powered n: it was real and UNDERestimated | pre-PPO **+1.025** worse | n=2400 | SE 0.180, t=5.68 | 07-21 | ledger 2026-07-21; ppo_v5_round2_findings.md |
| ISMCTS at 1600 iters ties flat K=64 at 55x wall-clock (closed) | +0.533 (tie) | 300 paired deals | — | 07-15 | b835897 |
| Oracle-leaf evaluator error vs action-value gaps (closed) | RMSE 6.8 pts vs gaps 0.5–1.5 | 7,200 leaf states | — | 07-14 | 7a3abc3 |

## Speed and cloud certification

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| SDPA attention promotion gate (pre-registered) | pooled **+0.068** | n=3600 paired deals | ±0.133 (PASS both criteria) | 07-17 | 24bb45d; docs/sdpa_gate_preregistration.md |
| Local steady generation after SDPA | **6.32 s/deal** | 400-deal run, seed 777 | — | 07-17 | ledger header table |
| Measured steady speedup vs prior config | 1.51x (clean); 1.93x vs original (soft) | — | — | 07-17 | ledger header |
| H100 JIT steady generation | 3.24 s/deal (1.95x local); $2.69/1k deals | 300 deals | — | 07-17 | ledger, H100 session |
| H100 cross-hardware gate, JIT stack | FAIL on power: mean -0.010, UB +0.331 vs +0.30 | n=3000 | SE 0.2072 | 07-17 | ledger |
| H100+AOTI steady generation | **2.22 s/deal** (2.85x local); $1.84/1k deals | 300 deals | — | 07-18 | ledger, H100 AOTI session |
| H100+AOTI cross-hardware gate (certification) | mean **-0.139**, UB **+0.064** < +0.30 → PASS | n=8000 | SE 0.123 | 07-18 | ledger |
| First cloud iteration: ops clean, strength FAIL | gate +0.450 (n=600); $7.02 | 3,500 deals gen | p 0.90 | 07-18/19 | ledger |

## Gate re-powering and PPO campaigns

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Search gate re-power 600→2400; re-verdict on cloud candidate | **+0.679** definitively worse | n=2400 | SE 0.169, t=4.0 | 07-19 | ledger; 7f484f9 |
| PPO round 2: searched strength flat | pooled **-0.078** | 9,600 paired deals (4 trials) | SE 0.081; 95% CI [-0.24, +0.08] | 07-19/20 | ledger; ppo_v5_round2_findings.md |
| PPO raw gains genuine vs neutral opponents | -0.654 and -0.636 | n=2500 each | SE ~0.143/0.144, p<1e-5 | 07-21 | ledger; ppo_v5_round2_findings.md |
| First raw-line promotion | neutral raw **-0.619**; guard UB +0.187 | n=2500 / n=2400 | SE 0.141, p=1e-5 | 07-21 | fff75a2; ledger |
| PPO raw gain is one-shot vs new baseline | pooled -0.093 | 7,500 paired deals | SE 0.074 | 07-21 | ledger |
| v5-L from-bank distills fail | +3.988 / +3.776 | n=2500 each | SE ~0.175 | 07-22 | ledger |
| Fresh-bank warm-start distill fails (12.5k deals) | **+0.479** | n=2500 | SE 0.144, p=0.9996 | 07-23 | ledger |
| Sharpen 2.0 halves the degradation; saturates (4.0 worse) | +0.248 / +0.254 / +0.470 (s=2/3/4) | n=2500 each | SE ~0.14 | 07-23 | ledger |
| 255k further PPO games on best candidate: flat-to-negative | +0.24 → +0.428 across stages | n=2500/stage | SE ~0.14 | 07-23 | ledger |
| Deployed player vs 07-14 calibration opponent | **-1.016**/deal stronger | 1,200 paired deals | SE 0.234, p=0.00002 | 07-23 | ledger |

## Match era — promotions and the pivot

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Score-blind baseline (+~2 pts/deal over anchors) wins only ~30–37% of 4-seat matches | ~30–37% vs 25% chance | 60-match calibration | — | 07-23 | ledger, Phase 1 |
| **Match promotion #1** | placement **-0.085**; raw -0.233 | n=800 matches | SE 0.041, p=0.018; raw p=0.043 | 07-24 | ledger; milestone 1784888158 (25db6f93) |
| **Match promotion #2** (compounding) | placement **-0.133**; win 36.0% v 31.5% | n=800 | SE 0.040, p=0.00044; win p=0.011 | 07-24 | ledger; milestone 1784900322 (9cb0ba9f) |
| **Match promotion #3** | placement **-0.087**; win 39.8% v 35.9% | n=800 | SE 0.036, p=0.008; win p=0.025 | 07-24 | ledger; milestone 1784920549 (10abe622) |
| Cumulative vs fixed anchors after night 1 | win 26.8%→39.8%; placement 2.44→2.05 | — | — | 07-24 | ledger |
| Trial 6: first search-guard veto (match PASS, substrate FAIL) | match -0.121 (p=0.0006); searched +0.477, UB +0.739 | n=800 / n=2400 | SE 0.037 / 0.159 | 07-24 | ledger |
| Bridge: match-blind SEARCH still beats match-aware RAW at match play | win 50.5% vs 38.0%; placement -0.175 | n=200 matches | discordant 51:26, McNemar p=0.006; placement p=0.068 | 07-24 | ledger; 1130e38 |

## Match-aware search program

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Equity model calibration: ECE below clustered noise floor | ECE 0.0037 vs floor 0.0575 (agg); Brier 0.614 agg / 0.336 near-terminal | 5k-match natural holdout (2,000 S2 matches) | match-level cluster bootstrap | 07-25 | verdicts/diagnostics.json |
| Equity net selected over both frozen lookups | Brier 0.614 vs 0.645 | holdout | — | 07-25 | verdicts/selection.json |
| Flip/SNR spine gate: **HALT** | tension flip 38.9% (≥5% floor OK) but SNR 0.62 < 1.0; deal-point reference 0.86 | 660 tension / 11,245 decisions | — | 07-25 | verdicts/flip_snr.json (ledger entry quotes 36.8% / 0.41 / 0.57 — see note below) |
| Confident flips at K=64 (flips are ~97% noise) | tension 1.59%, runaway 3.13%, early 1.32% | probe decisions | — | 07-25 | ledger 2026-07-25 |
| K=256-endgame: confident-flip rate in tension | 2.6x vs flat K=64; cost +37%/match (19.2→26.2 s/pair) | probe v2 | — | 07-25 | docs/experiment_rules.md #15; 003a846 |
| Behavioral diagnostics (moon-attempt / leader-dump directions) | [NEEDS CITATION — tooling and behave_*.csv exist; no recorded verdict found] | — | — | 07-25/26 | ea2d33e |
| **N=8000 validation: match-aware search beats frozen match-blind reference** | **48.91% vs 44.47% = +4.44 win-pts (SE 0.68)** | N=8000 paired matches | discordant 1668:1313 (q=0.373), McNemar one-sided **p≈5e-11**; all 8 shards positive (+2.4..+6.6) | 07-27 | ledger 2026-07-27; 02551fc; data equity_data/validation_v1/ |
| Placement structure: P2→P1 AND P2→P4; mean place WORSE | P1 3913v3558, P2 1028v1838, P4 1780v969; mean 2.098 v 1.980 | N=8000 | — | 07-27 | ledger |
| Exploratory: effect by match-length tercile | +13.3 / +0.9 / -5.9 win-pts (short/mid/long) | N=8000 | exploratory, endogenous split | 07-27 | ledger |
| Validation cloud cost | $62.72 actual vs ~$46–48 projected | — | — | 07-26/28 | ledger |

## Evolved regime

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Trials 1–4 pooled under evolved guard (motivated match-gate re-power) | -0.027 | n=3200 pooled | ±0.017, p~.06 | 07-28 | ledger |
| Match gate re-power 800→3200: power vs true -0.05 | 43% → 90% | — | — | 07-28 | ledger |
| **Match promotion #4** (first at n=3200) | placement **-0.029**; guard +0.029, UB +0.292 (pass by 0.008) | n=3200 / n=2400 | SE 0.017, p=0.0456 | 07-28 | ledger; milestone 1785273667 (cbfde942) |
| Search guard re-power 2400→4800: neutral-candidate pass rate | ~61% → ~86% | — | — | 07-28 | ledger |
| **Match promotion #5** (re-power vindicated) | placement **-0.031**; win **53.3% v 50.5%**; score -0.98; guard +0.072, UB +0.258 (old n would give ~+0.335 = false veto) | n=3200; guard n=4800 | p=.0247; win discordant 499:407, p=.0012; score p=.0078; guard SE 0.113 | 07-29 | ledger; milestone 1785322724 (8a89da90) |
| Analyzer before/after vs v4-m10 (2,000 deals, 16,000 games/side) | baseline 6.11 avg pts / 36.1% deal wins vs v4-m10 7.35 / 27.3%; solo diff -2.134 | 16,000 games | solo_diff p≈0 | 07-28 | analyzer_history.csv 2026-07-28 rows; 222acfe |
| Known weakness (unchanged): moon defense | 51.5% vs v4-m10 61.1%; moons conceded 272 vs 151 | 2,000 deals | — | 07-28 | analyzer_history.csv; RELEASE_PLAN sec. 3 |

## Expert iteration (era 8)

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Wedge fix: row cap bounds VRAM | peak 23.9 GB pre-fix → 12.9 GB at 14 threads; no wedge over ~4.5 h | — | — | 07-30/31 | ledger; 45821a6 |
| Row cap throughput surprise | 44 s/match at 5 paced threads vs 37 at 14 unpaced pre-fix | — | — | 07-30 | ledger (clean A/B still pending) |
| Expert-iter bank | 333,415 records; 72.8% natural, 27.2% seeded (~4.5x tension-enriched) | — | — | 07-31 | ledger |
| Soft-target distills un-sharpen the champion | entropy 0.32 → 1.04–1.08; teacher-match below baseline | holdout | — | 07-31 | ledger |
| Hard-argmax distill imitation metrics | holdout teacher-match 60.1%; tension +10.2 over baseline | holdout | — | 07-31 | ledger |
| **Expert-iter v1 one-shot gate: FAIL (decisive)** | win **39.9% v 50.3%**; placement **+0.292** | n=3200 matches | discordant 377:710; placement SE 0.019 (~17 SE) | 07-31 | ledger; 88ff398 |

## Expert iteration v2 — filtered targets (era 8 close)

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| v2 confident-record bank (demand-aware, per-family reserves) | ~1.16M records; natural 51,715 confident + six seeded families 8.1–9.5k each | — | — | 08-04 | ledger; docs/expert_iter_v2_prereg.md |
| Recipe freeze HALT: both prereg anchor coefs violate entropy diagnostic | ratios 3.03 / 2.35 (coef 0.25 / 1.0) vs <=2.0 bar | holdout | — | 08-04 | docs/expert_iter_v2_freeze_report.md; verdicts/expert_iter_v2_freeze.json |
| Anchor dose-response (holdout-only, pre-unblinding): stronger anchor improves ALL axes | teacher-match 0.594→0.688; non-conf KL 1.62→0.229; entropy ratio 3.03→1.76 (coefs 0.25→4.0) | holdout | — | 08-04 | freeze report; verdicts/expert_iter_v2_freeze_exploration_*.json |
| Registered amendment: lambda=4.0 frozen (supersedes {0.25, 1.0}) | — | — | — | 08-04 | prereg amendment (user-approved) |
| **All 5 binary mixes significantly WORSE than baseline** | placement **+0.1011..+0.1554** | 6,400 (block, match) pairs per arm | hier. SE 0.0026–0.0168; one-sided max-T p_adj = 1.0 | 08-05 | docs/expert_iter_v2_results.md; verdicts/expert_iter_v2_[a-e]*.json |
| **All 3 continuous-certainty arms identical to baseline** | delta -0.0010 / +0.0088 / +0.0045 | 6,400 pairs per arm | all 95% CIs cross 0 | 08-05 | expert_iter_v2_results.md; verdicts/expert_iter_v2_[f-h]*.json |
| Registered contrasts (enrichment f−g; size f−h): both null | -0.0098 (SE 0.0073); -0.0055 (SE 0.0075) | — | indistinguishable | 08-05 | expert_iter_v2_results.md |
| **CLOSURE: any equity-scored-target recipe (binary or continuous)** — v1 noise hypothesis refuted; the ordering signal is inert for match play | — | — | — | 08-05 | docs/experiment_rules.md closure entry |

## Exploiter league — round 1 and the round-2 teacher check (era 9)

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Phase A instrument PASS: AGG completion vs baseline defenders | **0.515 moons/deal** (77x background 0.0067) | 402 matches / 2,535 deals | check1 pass | 08-06 | docs/exploiter_league_phaseA.md |
| Phase A: SEL completion and attempt rate vs baseline | 0.367 moons/deal; attempt 71.2% | 402 matches | check3 band [0.02, 0.90] pass | 08-06 | exploiter_league_phaseA.md |
| Phase A ordering check: v4-m10 defends better than baseline (the hole is real in-instrument) | SEL held to **0.237** vs 0.367 | 402 matches | CIs disjoint: [0.223, 0.252] vs [0.349, 0.385] | 08-06 | exploiter_league_phaseA.md |
| Phase B clone certification: SEL clone | 0.2242 moons/deal (retention >=50% bar) | 120 matches | [0.196, 0.252] PASS | 08-06/07 | docs/exploiter_league_phaseB.md |
| Phase B: AGG d192 clone HALT (real miss, confirmed) | 0.2377 (retention 46%) | 500 matches | [0.224, 0.252] below bar | 08-07 | exploiter_league_phaseB.md |
| Phase B: AGG d256 retrain passes its single registered shot | **0.2906** | 500 matches | [0.276, 0.306] PASS | 08-07 | exploiter_league_phaseB.md |
| **Round 1 defense gate: first pass ever (PPO exposure, monotonic)** | -0.031 → -0.047 → **-0.250 moons/match** | 64 CRN-paired matches/trial | p=0.029 (trial 3) | 08-07/08 | verdicts/exploiter_r1_defense_gate_r1t[1-3].json; r2 prereg sec. "round 1 established" |
| Round 1 gates 2+3: same candidate FAILS both protections | match NI +0.005, UB **+0.034** vs +0.030; search **+0.267**, UB **+0.453** vs +0.3 | n=3200 / n=4800 | SE 0.0176 / 0.1127 | 08-08 | verdicts/exploiter_r1_gates23_r1t3.json |
| **Teacher check: search defenders halve moon concessions vs raw** | **1.208 vs 2.417 moons/match**; +13 counter-moons/440 deals | CRN-paired, gate seed block | t=-8.3, p<1e-5 | 08-08 | exploiter_r2_teacher_check.json; 92e62e0 |
| Round 2 (anchored defense distillation): pre-registered, corpus in flight | volume condition met early: 38,029/30,000 moon-alive decisions at SEL ~30% | live read | HALT checks all clean (non-binding until corpus complete) | 08-09 | docs/exploiter_league_r2_prereg.md; validate_r2_corpus.py (cea23a4) |

## League rounds 2-3 close; visit-count distillation (era 10)

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Round 2 (anchored defense distillation): corpus validated, first grid fails drift screen, KL-anchored regrid passes screen, both picks dead-null at the defense gate | best +0.016 moons/match | 64 CRN matches/pick | p=0.56 / p=0.80 | 08-09 | docs/exploiter_league_r2_results.md (c9e45cd) |
| Round 2 pass-region diagnostic: the drift screen's >=97% bar excludes the known defense-pass region ~7x; teacher-match is a dead currency | r1_t3 changed 22.4% of ordinary decisions; play-match 0.537 vs 0.540 | replay analysis | decisive (registered diagnostic) | 08-09 | diag_pass_region.py table in r2 results (58685d1) |
| Round 3 (anchored PPO): dose not controllable at trial scale, stage-0 HALT | drift 2.84% (lambda 1.0), 3.85% (lambda 0.4) vs [5, 15]% band | 2 calibration trainings | band missed twice | 08-09 | docs/exploiter_league_r3_results.md (c3c6b3b) |
| Phase 2 teacher-signal validity (Stage B-2, K=256 reference) | same-pair Spearman in judgment zone; proceed via strength screen | 2 matches pooled | user-adjudicated per prereg | 08-10 | verdicts/p2_stageb2.json; prereg addendum |
| Phase 2 Stage C strength screen: tree teacher not materially weaker than deployed flat searcher | screen PASS (band UB <= +1.0) | n=800 CRN deals | pass | 08-10 | verdicts/p2_strength.json |
| Phase 2 Stage D distillation hits its objective | teacher-KL 0.8635 → 0.153 (**5.6x reduction**) | 188k records, holdout by match | freeze picks ep3/ep2 | 08-11 | verdicts/p2_stageD_freeze.json |
| **Phase 2 Stage E: faithful visit-count imitation makes the net WORSE (both picks HALT; direction closed)** | ep3 match **+0.083** placement (p~1.0), guard UB **+0.427**; ep2 match **+0.042** (p=0.997), guard UB **+0.318** vs +0.3 | n=3,200 matches + n=4,800 deals per pick | conjunctive gates, dose-response ep3>ep2 | 08-11 | verdicts/p2_gates_ep3.json, p2_gates_ep2.json; docs/phase2_visitcount_results.md |

Registered meaning of the era-10 close: with equity-ordering targets
(era 8) and visit-count targets (era 10) both measured non-improving,
BOTH available encodings of the searched teacher's knowledge are
closed for the 7.6M net. The capacity conversation (v6) proceeds under
its own preregistration.

## v6 — capacity + structure (era 11, closed 08-16)

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Prereg signed: obs v2 + seat-token net + fresh bank with defense pressure + control arms + standard gates | stages 0-5 registered | - | binding | 08-11 | docs/v6_prereg.md |
| Stage 0 obs v2 verified vs independent winner recursion; v1 consumers bit-identical | 17,940 decisions / 32 matches all-pass; 8a89da90 identical on 556 vs 882 inputs | 512 states | hard asserts | 08-11 | validate_obs_v2.py (3e01864) |
| Stage 1 HeartsNetV6 (57 tokens: +4 seat tokens, moon/points aux heads) | **19.37M params, 2.55x v5-M** | - | validator all-pass | 08-11 | validate_v6_net.py (53b82cd) |
| Stage 2 recorder (HMR3) A/A byte-identical incl. CUDA; queue-certified locally | 6,154-record instrument check | 9 matches | byte-compare pass | 08-11 | validate_v3_records.py (e44e9fb, 0087d4d) |
| Stage 2 generation: 2,304-match bank on 4x H100 (cloud), 1/8 shooter-clone matches, attacker never recorded | **1,524,821 records**, all checks pass; $96.31 cloud | 24 chunks x 96 | validator all-pass | 08-12 | v6_prereg.md stage 2; docs/v6_postmortem.md §4 |
| Stage 3: structure helps imitation at fixed scale; scale alone buys nothing | arm b vs c CE **0.838 vs 0.868**, teacher-match 64.2% vs 63.0%; arm a (19.37M) ties arm b (CE 0.8413 vs 0.8381) | v6 bank holdout | single seed per arm | 08-13 | docs/v6_postmortem.md §4–5 (F1, F2) |
| Stage 3 screens: every from-scratch distill lands behind the champion | a **+0.828** (SE 0.155), b +0.628 (0.153), c +0.594 (0.143) /deal | n=2500 each | single seed each | 08-13 | v6_postmortem.md §4 |
| **Stage 4 HALT: match-PPO from the distill damages it** (three strikes vs its own lineage) | placement **+0.296 → +0.167 → +0.080** | n=3200 per trial | SE ~0.022 | 08-13 | docs/v6_next_plan.md §1; 97a8a74 |
| Data-scaling probe: imitation is data-bound | S2→S3 (1.0M→1.5M records) CE −0.0217 [−0.0240, −0.0194], teacher-match +0.89 pp | 123 paired holdout matches | Holm q<1e-4 | 08-15 | docs/v6_data_scaling_prereg.md §9; verdicts/v6_data_probe.json |
| **Addendum A: strength saturated between 1.0M and 1.5M records** → Stage-2b not proposed, v6 shelved | S3 − S2 **+0.018/deal** (SE 0.074) | 2 seeds × n=5000 paired | 95% CI [−0.127, +0.163] | 08-16 | v6_data_scaling_prereg.md §11; docs/v6_postmortem.md |

A discovered representation wart is recorded with Stage 0: the v1
observation's score/void context blocks are absolute-seat while the
net never receives its own seat index, so per-opponent deal points
were structurally unattributable before obs v2's relative-frame
capture planes (class docstring, hearts_net.py).

## Moon defense on a fixed champion — league rounds 4–5 (era 12)

Fast probe Δ = moons conceded per match vs the champion's defenders,
clone SEL attacker, CRN-paired; negative = defends better.

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Fast defense probe validated: reproduces the search-SEL gate's ordering; r1-t3's defense replicates at ~10x power | r1-t3 **−0.235** (SE 0.041) | n=1,000 per net | p<1e-4 | 08-16 | docs/exploiter_league_r4_results.md; verdicts/r4_stage0_validation.json |
| Round 4: anchored placement-reward PPO from 8a89da90 — no cell gate-eligible (closed for this baseline) | best cell A **−0.082** (SE 0.037); D/B/C +0.006 / −0.019 / +0.033 | n=1,000 per cell | A p=0.014; bar point ≤ −0.10 | 08-17 | r4 results; verdicts/r4_fastprobe_{A,B,C,D}.json |
| Round 4 Addendum R: block-credit reward shaping — not eligible | R1 −0.063 (0.037), R2 −0.056 (0.037) | n=1,000 each | p 0.046 / 0.066 | 08-17 | r4 results; verdicts/r4_fastprobe_R{1,2}.json |
| T0 information probes on the champion (linear, frozen 8a89da90) | per-seat points R² **0.62** (raw input 0.39); moon-alive AUC 0.975 given points taken (raw 0.911); Q♠ holder acc 0.93 (raw 0.84); per-card taken-by **0.784 = raw 0.787** (capture attribution absent) | 21,477 test records, split by match | — | 08-17 | docs/exploiter_league_r5_prereg.md §3.1; verdicts/r5_t0_info_audit.json |
| T1: public threat information helps from-scratch students | arm b (obs v2) **−0.117** (SE 0.041) vs arm c (obs v1) +0.126 (0.041); strength b vs c −0.246/deal (SE 0.103) | n=1,000 / n=5,000 | p=0.002 (b) | 08-18 | r5 prereg §3.2; verdicts/r5_t1_fastprobe.json |
| **Round 5: zero-init obs-v2 adapters on the champion never become a used pathway** | mechanism E − C **+0.022** (SE 0.038), UB95 +0.097; adapter mean \|w\| ≈ 0.006 | 4 trials × n=1,000 | NULL | 08-18 | docs/exploiter_league_r5_results.md |
| Round 5 Addendum W: warm-started adapters disturb the champion at every dose → **additive inputs on 8a89da90 closed** by both delivery methods | drift 34% / 36% vs 3% bar | holdout | HALT at acceptance | 08-18 | r5 results ("Standing after round 5") |

## The gated ensemble — league rounds 6–13 (era 12)

A gated ensemble keeps the champion 8a89da90 for ordinary play and
hands states a router flags as moon threats to a specialist net; the
whole thing exports as one raw module. Defense gate = moons conceded
per match to the SEARCH shooter (SEL), CRN-paired; NI = match
non-inferiority vs the comparator (placement UB95 ≤ +0.030; from
round 10, also win rate LB95 ≥ −0.025).

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Round 6: champion + arm b ensemble is non-inferior at match play | placement +0.003 (SE 0.006), UB95 +0.013 | n=3,200 | PASS | 08-18 | docs/exploiter_league_r6_results.md; verdicts/r6_ni_n3200.json |
| **RETRACTION: the round-6 defense gate never tested the candidate** (882-dim defenders were zero-filled in the engine; every candidate run replayed the champion) | verdict VOID; engine fixed | — | — | 08-19 | r6 results; b7c25e9 |
| **Match promotion #6 = v6** (round 7): champion + v6 arm a routed by arm a's moon head; raw-only, search substrate unchanged | defense **2.559 → 1.816, −0.742** (SE 0.071), 29% fewer; NI placement −0.011 (SE 0.007), UB95 +0.0004 | n=256 primary / n=3,200 | t=−10.4, p<1e-20 | 08-21 | docs/exploiter_league_r7_results.md; milestone 1787333162 (8d7816d1) |
| Round 8: training the specialist in role against clones learns the clone, not the search attacker | L2 cell transfer vs promoted **−0.016** (SE 0.118); NI FAIL placement +0.036 (SE 0.009), UB95 +0.051 | n=128 / n=3,200 | CI [−0.25, +0.22] | 09-13 | docs/exploiter_league_r8_results.md |
| Round 9: a moon-outcome penalty makes trained defense transfer to the search attacker, at a strength cost | cell B pooled transfer **−0.672** (SE 0.073); cost +0.141/deal (SE 0.036) | n=256 / paired screens | CI [−0.81, −0.53] | 09-16 | docs/exploiter_league_r9_results.md |
| Round 10: the round-9 B1 ensemble fails NI placement by 0.0018 | placement +0.0180 (SE 0.0084), UB95 **+0.0318**; win LB95 −0.0109 (pass) | n=3,200 | conjunctive FAIL | 09-18 | docs/exploiter_league_r10_results.md; verdicts/r10_B1_ni_verdict.json |
| Round 11 frontier: B1's ordinary-play cost lives in its lowest-confidence gated states | cost /deal vs promoted: T_hi 0.10 +0.103 → 0.17 −0.002 → 0.26 −0.022 | n=10,000 paired per arm | SE 0.019–0.036 | 09-20 | docs/exploiter_league_r11_results.md; verdicts/r11_stage1_frontier.json |
| **Match promotion #7 = v6.1** (round 11, E25): two-tier router, B1 specialist above p 0.26 | defense **1.816 → 1.500, −0.316** (SE 0.091); NI placement +0.0020 (SE 0.0034), UB95 +0.0075; win LB95 −0.0027 | n=256 / n=6,400 | p=0.0003 | 09-20 | r11 results; verdicts/r11_E25_*.json; milestone 1789949580 (710c2102) |
| v6.1 vs the raw champion on the search attacker | 2.544 → 1.522, **−1.022** (SE 0.069) | n=320 pooled | p<1e-38 | 09-20 | r11 results (item 2c) |
| Round 12: the flat search pass is WORSE than the champion's raw pass (passing domain closed) | **+0.364 points/passing deal** (SE 0.077); oracle self-agreement 25.1% | 7,520 passing deals | t=4.76, p=2e-6 | 09-26 | docs/passing_audit_r12_results.md; verdicts/r12_passing_audit.json |
| Round 12′: threat-state search bank yields no eligible module | search-judged router holdout AUC **0.59**; distilled specialist entropy 1.23–1.37 vs cap 1.0; A75 cost +0.107/deal (SE 0.033) | 23,082 judged states; n=10,000 paired | closed by rule | 10-03 | docs/threat_bank_r12b_results.md; verdicts/r12b_*.json |
| **Match promotion #8 = v6.2** (round 13, E50): v6.1's nets with tier-2 threshold 0.17 | defense **−0.266 moons/match** (SE 0.052), 1.512 → 1.246; NI placement +0.0025 (SE 0.0032), UB95 +0.0078; win LB95 −0.0050 | n=512 pooled / n=6,400 | t=−5.12, p=2.2e-7 | 12-12 | docs/exploiter_league_r13_results.md; verdicts/r13_E50_*.json; milestone 1797095013 (d6990fa1) |
| v6.2 vs the raw champion on the search attacker (descriptive) | 2.544 → 1.328, **−1.216** (SE 0.070) | n=320 | not registered | 12-12 | r13 results |

All three ensemble promotions are raw-only: the served search substrate
(3a2abd36 + efdfee07) is unchanged throughout, and the champion
8a89da90 still plays ~95% of decisions. Ordinary play has not moved
since July; every promotion in this era is a moon-defense gain at
non-inferior match play.

## External moon check — Bruno Tourwé's independent bench (2026-12-12)

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| Adapter agrees with his referee (stage 1) and ignores hidden cards (stage 2) | legal sets equal on every play; answers fill-invariant | 429 deals / 1,000 positions | bench pass | 12-12 | equity_data/bruno_bench/adapter_stage{1,2}.json |
| His published moon figures reproduced exactly | v5 392/1000, v6.1 205/1000 | 1,000 deals each | exact match | 12-12 | docs/external_moon_check_bruno_bench.md |
| **v6.2 concedes fewer moons than v6.1 to his always-shoot attacker** | **165 vs 205 /1000**; discordant 23:63 | 1,000 paired deals | exact McNemar p=9.4e-6 (pre-specified) | 12-12 | verdicts/bruno_bench_moon_v62_vs_v61.json |

## T0 information audit — where the champion's ordinary play loses, and whether it lacks the information (2026-12-13)

Champion 8a89da90 (the net behind ~95% of v6.2's decisions), judged by
the served flat searcher at K = 256 with two cross-fitted seeds.
Registered outcome **O1**, weakly carried (see the results doc).

| Claim | Number | N | CI / p | Date | Citation |
|---|---|---|---|---|---|
| The searcher sees headroom in ordinary play (not flat) | **+0.00384 equity/decision** (SE 0.00025), UB95 0.0043 vs O3 threshold 0.001; confirmed-loss rate 10.7% | 10,234 states / 384 matches | match-clustered | 12-13 | docs/information_audit_t0_results.md; equity_data/t0_audit/partA_readout.json |
| The loss concentrates on leads and on holding Q♠ | lead: 27% of decisions, **53% of loss**; Q♠ in own hand: 16% / **39%** | same | mean > 2 SE each | 12-13 | same |
| The champion's linear read of opponents' points taken is poor; revealed voids, moon-alive and points/tricks left are decoded | B1 R² **0.52**; B2 AUC 0.96; B3 0.99; B6 0.97; B4 acc 0.92 (partial); B5 absent | 67,938 holdout records | registered bands | 12-13 | equity_data/t0_audit/partB_readout.json |
| Round 5's probes replicate | B1 (4-seat) 0.617 vs 0.624; B3 cond. 0.975 vs 0.975; B4 0.924 vs 0.932 | same holdout rows | same bands | 12-13 | results doc |

### Note on the flip/SNR figures

The ledger entry (2026-07-25) quotes tension flip 36.8%, SNR 0.41,
deal-point reference 0.57; the verdict JSON (equity_data/verdicts/
flip_snr.json) records 38.9%, 0.62, 0.86. Both record the same verdict
(HALT: flip floor passed, SNR threshold failed, reference also < 1.0).
The discrepancy between the two primary sources is flagged here per the
INDEX contract and should be resolved against the analysis script
before release; this table reports the machine-readable verdict values
with the ledger variant noted.

Cross-references: narrative context in docs/release/JOURNEY.md;
how these numbers were produced in docs/release/METHODOLOGY.md.
