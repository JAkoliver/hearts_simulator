# The gated-ensemble program — design space, plan and discipline (2026-08-18)

Status: PROGRAM DOCUMENT (routing + design record), not a prereg. Every
experiment below runs under its own signed pre-registration
(docs/experiment_rules.md). Written after the hybrid probe, the gate
ladder and the r6 signature; read this before proposing any ensemble
work. Companion records: docs/hybrid_specialist_probe.md (the probe, the
NI pass, the ladder), docs/exploiter_league_r6_prereg.md (the first
ensemble battery), docs/exploiter_league_r4/r5 results (why the champion
itself could not be moved), docs/v6_postmortem.md §7 (why "extend, don't
rebuild" and why single seeds mislead).

---

## 1. What it is, and what to call it

A **gated ensemble of raw policies**: a DEFAULT net plays every decision
except those a ROUTER hands to a SPECIALIST. Two frozen nets and a gate,
exported as **one TorchScript module** with 882-dim (obs v2) inputs — so
to the engine, the guard, the gates and the site it is a single raw net
(one or two forward passes per decision, millisecond latency, no search).
"Hybrid" is the shorthand in filenames; "gated ensemble" in prose. Every
gate uses PUBLIC information only (obs v2 is all public — v6 Stage 0).

Why this exists: two rounds measured that the champion 8a89da90 itself
cannot be moved on moon defense in-band (r4: a stable ~−0.056 moons/match
across six seeds regardless of reward shaping, threat density or dose)
and cannot be given new inputs additively (r5: zero-init adapters never
become a pathway; warm-started adapters disturb the trunk at any dose).
Meanwhile a from-scratch obs-v2 student (arm b) defends better than the
champion (T1, −0.117) but is 0.6/deal weaker overall. The ensemble takes
each net where it is good.

## 2. Instance on the table (round 6 candidate)

- default = champion 8a89da90 (556 prefix of obs v2);
- specialist = v6 Stage-3 arm b (v5-M architecture on obs v2 + aux heads,
  from-scratch distill of the searched champion, single seed);
- router = the specialist's OWN aux moon head: switch when
  max_opponent sigmoid(moon logit) > 0.1 and that opponent is moon-alive
  (~9.6% of play decisions).
Measured (docs/hybrid_specialist_probe.md): defense −0.247 ± 0.032
moons/match vs the champion's defenders (clone attacker) — twice arm b
alone, ≈ the r1-t3 pass — at +0.014 ± 0.031/deal (no measurable strength
cost); the cruder ≥1-point-rule variant passed match NI (UB95 +0.017).
Battery in progress (r6): NI → SEL defense gate n=320 → search guard.

## 3. Evaluation currency (settled; do not relitigate per experiment)

- Cheap loop (estimation, hours → minutes): the validated **fast defense
  probe** (n=1,000 CRN vs the champion's defenders, clone SEL attacker;
  SE ≈ 0.03–0.04) + **paired per-deal strength** (neutral raw, n=5,000,
  SE ≈ 0.03) on the SAME candidate. Both informs-only.
- Claim instruments (the standing battery, conjunctive, halt-default):
  **NI** match placement vs mixed anchors (UB ≤ +0.030); **SEL defense
  gate** n=320 vs the search shooter (fewer moons, α=.05); **search
  guard** n=4,800 (UB ≤ +0.3) with the ensemble as the search's raw
  policy. Deal points are reported, never gated — a defender pays points
  to remove 26-point tails; the champion's own promotions traded points
  for placement.
- **GATE-FIRES CHECK (rule from the retracted r6 gate, 2026-08-19):** the
  r6 defense-gate "null" was an artifact — the engine's 882-defender path
  zero-filled the obs-v2 extension, so the router never fired and the
  gate replayed the champion (byte-identical candidate CSVs across
  different candidates). Engine fixed (MatchRawPolicy assembles 882).
  RULE: before any C++-side measurement of an ensemble, verify its
  output CSV DIFFERS from the default net's on the same seeds; clone
  probes remain estimation-only and the search gate remains the claim.
  The attacker-transfer question (clone vs search shooter) is OPEN again
  — the AGG diagnostic showed all candidates defend both clones easily,
  and no valid search-side ensemble measurement exists yet.
- Registered secondary for ensembles: placement in a shooter-mixed field
  (SEL clone in 1/8 of matches) — where insurance is supposed to pay.
- Seed rule: ≥ 2 independent training runs for any specialist strength
  comparison (register 2026-08-16); an ensemble of frozen nets has no
  seed of its own, but its specialist is one draw of a recipe — say so.
- Selection provenance: routers/specialists chosen on the fast probe use
  seed block 740M; batteries use other blocks (720M/724–731M for the
  gate; NI/guard their own), so ladder selection cannot leak into gates.

## 4. The design space

### 4.1 Routers (state → which net plays)
1. **Hand rules** on public state (threat = opponent moon-alive & ≥ N
   points; any-alive; trick index; Q♠ status). Measured: the ≥1-point
   rule is the WORST gate (fires in low-value states, +0.10/deal); ≥3/6/10
   defend more for ~0 cost. Ceiling = what a rule can express.
2. **The specialist's own detector** — arm b's aux moon head thresholded.
   Measured best (τ=0.1: −0.247 at ~0 cost; τ=0.3: −0.182 at −0.03).
   A stronger/different specialist needs τ re-tuned.
3. **Cheap refinements** (each ~20 min on the ladder): soft mixture of the
   two probability vectors near the threshold; hysteresis / commit for
   the trick or until the threat dies (avoid incoherent mid-trick plan
   switches); a match-state veto (near-100 seats); champion-uncertainty
   conditioning (measured DEAD as a stand-alone gate: +0.026 defense,
   +0.049 cost).
4. **A dedicated router trained on search-judged labels**: for a state,
   the searcher (probe log) rates every legal action; label = which net's
   action it rates higher; train a small classifier on the champion's
   global token + the specialist's aux outputs. This uses search as a
   JUDGE of a choice between fixed policies — a different mechanism from
   the closed distillation directions (imitation targets for a policy).
   ~3 h of search to label ~20k states, minutes to fit; validate on the
   cheap loop before any battery. The right tool for "is the switch worth
   it for ME, here" (the 4-player public-good subtlety, §5).
5. **k-way routing** once several specialists exist (MoE); each new
   domain first needs a T0/T1-style audit: is there a specialist that
   beats the default there, and is the domain recognizable from public
   information.
6. RL-trained router (2-way action, sparse reward) — held in reserve;
   the labeling route is cheaper and less noisy.

### 4.2 Specialists (the expert that plays gated states)
1. **Specialist ladder with the router fixed** (~20 min per candidate; no
   training). The router and the specialist are DECOUPLED: arm b's moon
   head can route any net. Existing candidates: r1-t3 (the strongest
   defender the league produced, −0.235; failed guard/NI as a WHOLE net,
   but a specialist on ~10% of decisions confines its drift to the
   states where it is good), arm a (19M obs-v2 student, never probed for
   defense), r4/r5 candidates, other arm-b epochs.
2. **Train the specialist for its role** — PPO on the ensemble with the
   DEFAULT FROZEN: gradients reach only gated decisions; no anchor needed
   on the specialist (its drift is confined by the router); shooter
   clones in the pool; placement reward. Sidesteps the drift/guard
   problem structurally because the champion never changes; the
   specialist can be trained unanchored, r1-style. This is the first
   TRAINING step of the program (round 7), whichever way r6 lands on the
   defense axis. Readouts: cheap loop; battery on the winner. Also
   candidates for a specialist-side aux moon head so router and
   specialist can be re-tuned together.
3. **Purpose-built specialists**: distill the SEARCH DEFENDER's
   threat-state decisions into a small net (r2's corpus and recipe
   exist; r2 failed as a whole-net candidate under drift constraints,
   which a specialist does not have), or a from-scratch obs-v2 net
   trained only on threat states. Larger build; only if 1–2 plateau.

### 4.3 More specialists / more domains
Passing, endgame, under-attack, match-endgame (near 100). Each domain:
audit first (T0-style probes on the champion; disagreement corpus vs the
searcher; T1-style "does a student beat the champion there"), then a
specialist ladder, then a router. Composition is not free: every
addition changes the state distribution the others see — re-measure the
ensemble as a whole after each change; the battery always runs on the
ensemble as ONE module.

## 5. The four-player subtlety (recorded reasoning)
Blocking a moon is a public good among three defenders: the blocker pays
points, the other two benefit; the right blocker is state-dependent
(someone may already be forced to take the trick; someone near 100 must
not). We do NOT hand-design this. It lives in the SPECIALIST's policy
(which sees voids, plays, the partial trick, deal points and match
totals) and is learned in self-play where all defender seats run the
same ensemble; the search-judged router (4.1.4) captures the individual
side ("worth it for me here"); and outcomes are judged COLLECTIVELY
(the defense gate measures the table of three defenders) plus per-
defender placement.

## 6. Serving and product implications (recorded, not research)
A promoted ensemble is served as one 882-input traced module; the raw
play path must feed obs v2 (the site's engine already assembles 882 for
search); the router runs first so only the selected net is evaluated on
gated decisions. Search mode may keep the champion as its rollout
policy if the guard prefers it (search sees the threat itself) — a
deployment decision registered per round, not an override of the guard.

## 7. Sequencing — UPDATED 2026-12-12 (read this first in a new session)

**STATE (2026-12-12): v6.2 = round 13's E50 IS the promoted champion
(8th match-era promotion).** Milestone 1797095013 = equity_data/
exploiter_r11/r11_E50_ensemble.pth (**d6990fa1**, trace 228c8f35;
Hall_of_Fame copies hearts_model_milestone_1797095013.pth /
_882trace.pt) = v6.1 with the tier-2 threshold lowered 0.26 → 0.17
(gate `moonhead2:0.1:0.17`; same three nets 8a89da90 / a9653255 /
50492c6d). Battery vs v6.1 (docs/exploiter_league_r13_results.md): NI
n=6,400 Δplace +0.0025 (UB95 +0.0078), win LB95 −0.005; defense gate
pooled n=512 −0.266 moons/match (SE 0.052, p=2.2e-7; 1.512 → 1.246).
Raw-only promotion (search substrate 3a2abd36/efdfee07 untouched). Model
card docs/release/model_cards/hearts_ensemble_d6990fa1.md. Deployment:
same gate kind as v6.1, so no code change — new weights,
MODEL_MD5_EXPECT and the tier label on the perilune-site side.

**Previous state (2026-09-20): the v6.1 TWO-TIER ensemble was the promoted champion
(7th match-era promotion).** Milestone 1789949580 = equity_data/
exploiter_r11/r11_E25_ensemble.pth (**710c2102**, trace 85ee0851) = the v6
ensemble with a second router tier: p > 0.26 → the round-9 B1 specialist
(50492c6d); 0.10 < p ≤ 0.26 → arm a (a9653255, also the router); else the
champion 8a89da90 (gate `moonhead2:0.1:0.26`). Battery vs 8d7816d1
(docs/exploiter_league_r11_results.md): NI n=6,400 Δplace +0.002 (UB95
+0.0075), win LB95 −0.003; defense gate 1.816 → 1.500 moons/match
(−0.316, SE 0.091, p=0.0003; −1.02 vs the raw champion). Raw-only
promotion as r7 (search substrate 3a2abd36/efdfee07 untouched). Model
card docs/release/model_cards/hearts_ensemble_710c2102.md. Deployment:
perilune-site must merge upstream (hearts_net.py `moonhead2` gate) and
add 'moonhead2' to its moon-alive pre-filter set before serving.

**Previous state (2026-08-21): the arm-a ensemble was the promoted champion.** Round 7 passed
the full battery (docs/exploiter_league_r7_results.md): milestone
1787333162 = hybrid_champ_arma_moonhead_0p1.pth (8d7816d1) = 8a89da90
(default) + v6 arm a a9653255 (specialist) + arm a's moon head at τ=0.1
(router). Amendment 1: raw-only promotion — the served SEARCH substrate
keeps 3a2abd36/efdfee07 and hearts_web_model.pth stays 8a89da90 until
the site can serve 882.

**NEXT STEPS, in order (each behind its own prereg where it measures):**
1. DEPLOYMENT PREREQUISITE (perilune-site, not this repo): the raw play
   path must feed obs v2 (882) and load the ensemble module; the engine
   already assembles 882 for search. Until it lands, the site serves
   8a89da90 and the promotion is research-record-only. Serving-cost fix
   belongs with it: the τ-gate currently runs the 19M aux EVERY decision
   — add the cheap pre-gate and the single-aux-forward refactor below.
   PRE-GATE CORRECTION (site review, 2026-08-21): the safe pre-filter for
   the moonhead gate is "some opponent moon-alive" ALONE (the gate's own
   conjunct) — the earlier "moon-alive with ≥1 point" suggestion was the
   THREAT gate's condition and would skip ~5% of genuinely gated states
   (site measured 6/111). Passing may NOT be skipped either: the moon
   head exceeds τ=0.1 on ~0.4% of holdout pass states (max 0.155) — it
   is empirically quiet in passing, not structurally.
2. SINGLE-AUX-FORWARD REFACTOR — **DONE 2026-08-31**: fused path in
   HeartsHybrid.forward (moonhead-no-router only; gate_mask kept as the
   instruments' un-fused reference). Null contract PASS on 20k states
   (bit-identical to the released trace 9d9a4f49; gate == reference).
   Measured 1.51× at batch 1 / 1.70× at batch 256. New trace
   hybrid_champ_arma_moonhead_0p1_882_v2.pt md5 **4f6d396a** — same
   function, faster graph; prefer it for serving and all future
   ensemble measurements (checkpoint 8d7816d1 unchanged; hand the v2
   trace to perilune-site and optionally the models-v1 release).
3. PUBLISH THE WEIGHTS: upload Hall_of_Fame/hearts_model_milestone_
   1787333162.pth (+ constituent list + md5s) to the models-v1 GitHub
   Release per the open-weights policy (release assets, never tracked
   files); update the README weights table. USER/operator action.
4. ROUND 8 — **RUN AND CLOSED 2026-09-13: NO PROMOTION**
   (docs/exploiter_league_r8_prereg.md + _results.md). Training the
   specialist inside the ensemble (default + router frozen, gated-only
   recording, unanchored; 3 of 4 pinned trials run) learned the SEL
   CLONE decisively (fast probe −0.46/−0.49 moons/match vs promoted,
   replicated at lr 5e-5) but NOT the search attacker (transfer, cell
   pooled n=128: −0.02 ± 0.12) — the r6 clone-specificity effect
   reproduced under training — and paid a replicated ordinary-play cost
   (+0.17/deal neutral raw; NI gate FAIL +0.036 placement, UB95 +0.051
   vs +0.030). lr 1e-5 was worse on defense outright. Closed: clone-only
   pool pressure for specialist training. ROUND 9 must put SEARCH-ATTACK
   data in the loop (offline search-shooter matches → replay set;
   prioritized threat-state seeds) and/or reward the gated decisions
   with a defense-specific signal rather than only the match terminal.
   The promoted ensemble 8d7816d1 remains the champion of record.
5. ROUND 9 — **RUN AND CLOSED 2026-09-16: NO PROMOTION, BUT THE FIRST
   TRANSFER** (docs/exploiter_league_r9_prereg.md + _results.md). The
   deal-level MOON-OUTCOME PENALTY on gated decisions (cell B) made
   trained defense reach the SEARCH attacker for the first time: pooled
   −0.672 moons/match vs the promoted ensemble (SE 0.073, n=256; runs
   −1.01 / −0.34), comparable to the r7 promotion effect. The refreshed
   attacker alone (cell A) transferred nothing. Cost: +0.14/deal
   ordinary-play strength (pooled), which failed the E2 pre-screen (B1
   by 0.009) → battery not run. NEXT (round 10, own prereg): keep cell
   B's signal and control the cost — candidates: smaller penalty /
   penalty schedule, KL anchor to the init on gated states in non-
   shooter matches, router precision (τ) on the trained specialist —
   and calibrate E2 pre-data from the r9 numbers. An NI telemetry run
   on B1 (3 h) would tell whether +0.08/deal is already inside the NI
   bar; the user decides.
6. ROUND 10 — **RUN AND CLOSED 2026-09-18: NO PROMOTION** (docs/
   exploiter_league_r10_prereg.md + _results.md): B1's NI failed
   placement by 0.0018 (UB95 +0.0318 vs +0.030) with win rate
   indistinguishable — the objectives diverged; B1 became the cost-
   control target.
7. ROUND 11 — **RUN 2026-09-19/20: PROMOTION** (docs/exploiter_league_
   r11_prereg.md + _results.md). Two-tier router on the B1 specialist,
   no training: an outcome-blind exposure census fixed three arms (B1
   plays the top 75/50/25% of gated decisions); the frontier showed
   B1's ordinary-play cost lives in its LOWEST-confidence gated states
   (p 0.10–0.17; removing them took the cost from +0.10/deal to zero)
   while its defense sits above. E25 (T_hi 0.26) was selected
   mechanically and passed the full battery (STATE above). Runner-up
   E50 (T_hi 0.17: ~85% of B1's clone defense at zero screen cost) is
   recorded, unmeasured.
8. ROUND 12 — **PASSING AUDIT, RUN AND CLOSED 2026-09-26** (docs/
   passing_audit_r12_prereg.md + _results.md): the flat pass search
   (24 candidates × 24 determinizations re-ranking the champion's own
   proposals) is WORSE than the champion's raw pass by +0.364 points
   per passing deal (SE 0.077, n=7,520; +0.185 vs the anchor field);
   two seeds of the oracle agree only 25% of the time. Passing is
   closed as an imitation target of THIS oracle; a much stronger pass
   search or a learned pass value is a different, unaudited oracle
   (open, not pursued).
9. ROUND 12′ — **THREAT-STATE SEARCH BANK, RUN AND CLOSED 2026-10-03:
   NO ELIGIBLE MODULE** (docs/threat_bank_r12b_prereg.md + _results.md).
   23,082 gated states judged by the served flat searcher (K=256). The
   searcher is self-consistent (preference self-agreement 0.945) but
   says the routable upside is tiny (+0.002 equity/state at the oracle
   ceiling) and that B1's actions cost equity on average (−0.003): its
   champion-policy rollouts do not price a deliberate shooter, so its
   judgment and the moon-defense objective diverge. Learned router AUC
   0.59; the distilled specialist converged on the champion's equity
   with a flattened policy (excluded by the registered entropy cap);
   cell A reproduced r11's exposure/cost trade-off (A75: −0.22 clone
   defense at +0.107/deal). CLOSED: flat-search-as-judge with champion
   rollouts for router labels / specialist targets.
10. NEXT candidates (as of 2026-10-03): (a) the r11 runner-up E50 (T_hi
   0.17: −0.22/−0.26 clone defense vs v6.1 at ~+0.02/deal) meets r12′'s
   own screen bars — a direct battery vs v6.1 is the cheapest promotion
   candidate on the table (RUN as round 13, item 11); (b) a SHOOTER-AWARE oracle (the threatening seat rolled out
   by the SEL shooter policy) if search-judged defense is revisited;
   (c) belief-head quality audit; (d) cross-deal opponent memory
   (post-mortem §7.2).
11. ROUND 13 — **RUN 2026-10-04 → 12-12: PROMOTION** (docs/exploiter_
   league_r13_prereg.md + _results.md). Battery on E50 vs v6.1, no
   training: NI PASS (UB95 +0.0078, win LB95 −0.005); one pooled n=512
   defense test −0.266 moons/match (p=2.2e-7; r11 shards −0.17, fresh
   shards −0.36); guard PASS (STATE above). With E50 the r11 exposure
   frontier is used up: E75 (T_hi 0.12) failed r11's cost screen, and
   no threshold outside the registered three can be added after data.
   Open candidates are 10 (b)–(d).
Ops standing rules: ≤2 concurrent SearchEval for big traces; chunked
resumable drivers for guard-class runs (scripts/run_r7_guard_telemetry.py
is the template); judge runs by their own progress log; gate-fires check
before any C++ ensemble measurement.

## 7b. Original sequencing (2026-08-18, superseded above)
1. r6 battery on the current instance — DONE 2026-08-19: NI PASS, defense
   gate NULL vs the search shooter (attacker-transfer failure); see
   docs/exploiter_league_r6_results.md.
1b. Attacker-transfer diagnostic on the current ensemble (AGG clone probe,
   ~25 min) and the specialist ladder with r1-t3 (search-validated
   defender) under the same router, each with a search-SEL n=64 check.
2. Specialist ladder under the moon-head router (r1-t3, arm a, arm-b
   epochs) — an afternoon, cheap loop only.
3. Router refinements ladder on the best specialist — an afternoon.
4. Round 7 prereg: specialist PPO with the default frozen (4.2.2).
5. Round 8: search-judged router (4.1.4) if the fixed router is the
   limiter; then further domains (4.3) behind audits.
Ops: cheap loops at ≤ 8 workers BelowNormal in the day; batteries at
night (defense-gate candidate arms 4-wide from 00:00; guards ~4.5 h);
never stack > 3 arms per probe call (2026-08-18 incident).

## 8. Honest limits
An ensemble is a better RAW PLAYER (the project's goal as stated
2026-08-18), not a better single network; folding it back into one net
would be a distillation from a stronger, different-lineage teacher and
needs its own registration against the closed distill directions. The
clone-attacker probe may overstate defense against the search attacker
(base 1.48 vs 2.48) — r6's defense gate is the first check of that for
ensembles. Router quality is specialist-relative. Serving cost grows
with specialists unless the router runs first.
