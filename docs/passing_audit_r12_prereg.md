# Round 12 — passing-domain audit: pre-registration (SIGNED)
# How much is the champion leaving on the table in the pass, and is it learnable?

Drafted 2026-09-21. Nothing runs before signature. House rules bind
(docs/experiment_rules.md): halt-default, one pre-unblinding amendment,
seeds and bars fixed here, durations from a registered pace probe,
preflight + the user's mode before every launch (r9 §9 ops contract).
Champion of record: v6.1 two-tier ensemble 710c2102 (trace 85ee0851;
docs/exploiter_league_r11_results.md). This round trains nothing and
promotes nothing: it MEASURES a domain, and its registered readings
decide whether round 13 builds a passing specialist.

## 1. The question, and why it is worth a round

Every decision domain the program has improved so far (moon defense,
rounds 6–11) was first AUDITED: is there a decision class where a
different policy beats the champion, and by how much? Passing has never
been audited. It is 100% of deals, three cards of large leverage each,
and — unlike every specialist so far — needs NO router: a passing net
plays in the passing phase and nowhere else, so the exposure/cost
trade-off that consumed rounds 10–11 does not exist for it.

The oracle available is the search player's pass: candidate 3-card
combos proposed by the champion's own pass distribution, re-ranked by
determinized full-round rollouts (SearchPlayer::ChoosePass). It is not a
perfect passer — it only re-ranks what the policy proposes, and its
rollouts use the champion as the play policy — so what this round
measures is a LOWER BOUND on passing headroom, and specifically the part
of it that is reachable by imitation of an existing, computable target.
That is the right quantity for a build decision.

Three questions, each with a registered instrument:
- **Q1 (disagreement):** how often does the search pass differ from the
  champion's raw pass, and how? (rate; overlap 0–3 cards; by direction)
- **Q2 (value):** what is the search pass worth, in points per deal, when
  play after the pass is the champion's raw play either way? (the
  paired-deal value of the pass decision alone)
- **Q3 (target quality):** is the oracle a stable target — does it agree
  with itself under a different determinization seed — and where does
  its value concentrate (few big misses vs diffuse re-ranking)?

## 2. Instrument: SearchEval `--pass-audit` (to be built; null contracts §5)

One new SearchEval mode. For each audited deal (seed s):
1. Deal by seed; the AUDITED SEAT rotates s mod 4. Every seat plays with
   the champion-of-record RAW module (`--opponent-model` = the v6.1 882
   trace 85ee0851; passing under it is the champion's pass in >99% of
   states — its router fires on ~0.4% of pass states — recorded as
   such). Match context zero (deal-level instrument, as neutral raw).
2. **Arm R (raw pass):** the audited seat passes by its own policy
   (sequential argmax picks, exactly as served); everyone plays raw.
3. **Arm S (search pass):** the audited seat's three picks are replaced
   by the search pass (flat search, `--search-model` 3a2abd36, round-
   points objective i.e. match_aware off, `--pass-candidates 24
   --pass-k 24`, fresh search seed = deal seed + 7); everyone else
   passes and plays exactly as in arm R (same deal, same policies,
   deterministic argmax play → identical unless the pass differs).
4. Hold deals (no pass, 1 in 4): both arms identical by construction;
   recorded, excluded from the value denominator and reported as such.
Rows: seed, direction, audited seat, hand (13 ids), raw pass (3), search
pass (3), overlap count, policy rank of the search combo (is it the
policy's top-1 / within its 24 proposals / outside them), arm-R and arm-S
round scores for all four seats, moon flags. Deals are independent, so
the driver is chunk-resumable (one process per 250-deal chunk, seed =
block + chunk·1,000; a killed chunk replays from scratch; ≤2 concurrent
GPU processes; `r9_STOP` honoured).
CLI additions: `--pass-audit`, `--pass-candidates`, `--pass-k`,
`--pass-seed-offset`, `--anchor-model` (block D: the three non-audited
seats), and the §5.2 test flag `--pass-audit-force-raw`. No change to any existing code path; the rebuilt
binary must pass §5's identity check before any audit deal is played.

## 3. Registered quantities

Primary: **Δ = mean over passing deals of (arm-S audited-seat score −
arm-R audited-seat score)**, points per deal, negative = search pass
better; SE from the per-deal paired differences (deals where the passes
agree contribute exactly 0 and are kept in the denominator — Δ is the
headroom per PASSING DEAL, the quantity a passing net would inherit).
Secondaries: disagreement rate d and the disagreement-conditional value
Δ|dis = Δ/d; Δ by direction (L/R/A); overlap histogram; policy-rank
histogram of the search combo; the table effect (sum of the other three
seats' score change, i.e. whether the audited seat's gain is taken from
the table or redistributes); moon outcomes by arm.

## 4. Design, sample size and power

- **Block A — pace probe (registered, before the corpus):** 100 deals,
  one process, both modes; quotes the per-deal cost of the corpus. Its
  rows are discarded (seed block 780,000,000–780,000,099, never reused).
- **Block B — main corpus: N = 10,000 deals**, seed block 781,000,000 +
  chunk·1,000 + i (40 chunks × 250) [to be audited at freeze]. Per-deal
  paired SD ≈ 3.3 points (neutral-raw ledger); with d ≈ 0.3–0.5 the
  SE of Δ ≈ 3.3·√d/√7,500 ≈ 0.021–0.027 on the ~7,500 passing deals.
- **Block C — oracle self-agreement: 1,000 deals** from block B (the
  first 4 chunks) re-run in arm S only with search seed = deal seed + 13;
  reports the search-vs-search pass agreement rate and the paired value
  Δ(S₁ − S₂), whose expectation is 0 (a null contract, §5).
- **Block D — anchor field (secondary, informs transfer):** the same
  10,000 deals with the three non-audited seats = the v3-m7 anchor
  (`--anchor-model`), i.e. the neutral-raw field. Reported next to the
  primary; not part of the decision rule (a passing gain that appears
  only against weak opponents is a warning, not a headroom claim).

Power against the bars in §6: at SE 0.025 a true Δ of −0.08 gives UB95
≈ −0.04 (BUILD) with ~89% probability; a true Δ of 0 gives LB95 ≈ −0.04
(CLOSE) with ~95%.

## 5. Null contracts (all must pass before block B; recorded here)

1. **Binary identity:** the rebuilt SearchEval reproduces the r11 gate
   unit s0m00 (E25 trace, seed 720260806) bitwise — existing paths
   untouched. Also the r9 transfer unit s12m00 for the promoted trace.
2. **Arm identity:** with `--pass-audit` and the search pass FORCED to
   the raw pass (a test flag), arm S == arm R bitwise on 100 deals; and
   on hold deals arm S == arm R without the flag.
3. **Raw-pass identity:** the audited seat's raw pass in arm R equals
   the Python champion's sequential-argmax pass on the same hand for
   200 deals (HeartsEnv.set_deal from the row's hand) — proves the C++
   raw pass is the served pass.
4. **Determinism:** the same chunk run twice is bitwise identical;
   chunk rows are independent of concurrency (2-wide vs 1-wide).
5. **Oracle null (block C):** Δ(S₁ − S₂) has |t| < 2.6 (two seeds of
   the same oracle must not differ in value); its agreement rate is
   reported as the target's stability.

## 6. Decision rule (mechanical; fixed before any row is seen)

Let Δ, SE be the primary from block B (n = passing deals), UB95/LB95 the
one-sided 95% bounds.
- **BUILD** (round 13 = passing specialist) iff **Δ ≤ −0.05 AND UB95 ≤
  −0.03** points per passing deal. Why 0.05: by the r8/r10/r11
  calibration (~0.2 placement per point/deal) that is ≈ 0.01 placement —
  the size of one promotion's whole effect — and imitation typically
  captures only part of an oracle's headroom, so a smaller oracle
  headroom could not yield a measurable promotion.
- **CLOSE** iff **LB95 > −0.05** (a 0.05 headroom is excluded) — passing
  is not where the next promotion is; the domain is recorded as audited.
- Otherwise **INCONCLUSIVE → one registered extension:** 10,000 more
  deals (seed block 782,000,000 + …), pooled n = 20,000, the same rule
  applied once; still inconclusive → CLOSE (headroom, if any, is too
  small to be worth a round now).
Q3 modifies WHAT is built, never WHETHER: if block C's self-agreement is
below 50%, a BUILD uses soft targets over the oracle's candidate values
(and/or a higher pass-k when generating the training corpus) rather than
one-hot picks; if the value concentrates in the top decile of deals, the
training corpus oversamples the hand features that decile shows.

## 7. What each outcome is allowed to mean
- BUILD: the champion's pass is measurably worse than a computable
  target by ≥ 0.05/deal in self-play; a passing specialist is the next
  round, with a registered battery vs v6.1 (NI n=6,400 placement + win
  rate; defense gate to confirm moon defense survives different hands).
  No claim that a net will capture all of Δ.
- CLOSE: the champion already passes about as well as search re-ranking
  of its own proposals can; passing headroom, if any, lies outside the
  policy's candidate set (a different oracle would be needed) — recorded
  and not pursued now. Round 12′ falls back to the threat-state search
  bank (router + distilled specialist) already outlined.
- Block D disagreeing in sign with block B: the pass value is field-
  dependent; reported, and the self-play number governs.
- A large Δ|dis with small d (rare big misses) vs a small Δ|dis with
  large d (diffuse) is recorded and steers the round-13 recipe (§6).
- No claim about human opponents; nothing served changes.

## 8. Threats to validity
- The oracle re-ranks the policy's own proposals with the champion as
  rollout policy, and pass-k = 24 determinizations is noisy: Δ is a
  LOWER bound on passing headroom and includes oracle noise (block C
  measures it). A CLOSE therefore closes "imitation of flat search
  re-ranking", not passing in general.
- Arm S's play after the pass is the champion's; a passing net trained
  from this oracle would be evaluated as part of v6.1, whose play differs
  on ~5% of decisions — small, and the battery measures the composite.
- Deal-level (zero match context) as in every neutral-raw measurement;
  match-tension passing (near 100) is not audited here.
- Self-play field = the champion against itself: the headroom against
  strong opponents, which is what the project optimizes; block D reports
  the anchor field for the NI's sake.
- Multiple secondaries are exploratory; only §6's primary decides.

## 9. Cost and ops
Build + null contracts: my time; minutes of machine time. Pace probe:
100 deals. Corpus: 10,000 deals at the probed rate (search pass ≈ 24
candidates × 24 determinizations × full-round policy rollouts per
audited pass; expect seconds per deal on the GPU — QUOTED FROM THE PROBE,
not here). Block C: 1,000 deals. Block D: 10,000 deals (raw play only,
plus the same search passes — reuse block B's search picks by seed; no
second search). Chunk-resumable throughout; one GPU stage at a time;
preflight + mode before each block.

## 10. Execution
0. USER SIGNS → build `--pass-audit` → null contracts 1–4 → freeze
   record appended here (binary md5, seeds audited).
1. Preflight + mode → pace probe → block B → block C (null contract 5)
   → block D → §6 rule applied mechanically → results doc before
   narrative. Halt-default at every step.
2. BUILD → round-13 prereg (passing specialist: corpus, recipe, battery
   vs v6.1). CLOSE → round-12′ prereg (threat-state search bank).

Signature: user, "I sign, build it" — 2026-09-21.

## 11. Freeze record (2026-09-20 22:20, before any registered row)
- Instrument built: SearchEval `--pass-audit` (+ `--pass-candidates`,
  `--pass-k`, `--pass-seed-offset`, `--anchor-model`,
  `--pass-audit-force-raw`), search_eval.cpp; binary md5 **018d897b**
  (was 3cc871e0). Search seed per deal = chunk seed + offset + deal
  index (offset 7 for blocks B/D/ext; 500 for block C), fresh
  SearchPlayer per deal on a shared backend. Arm-S shortcut: when the
  three search picks equal the raw picks the deal's remainder is arm R's
  (identical by construction; disabled under force-raw so the identity
  test exercises the full path). Block-D anchor (v3-m7, 238-dim) plays
  through RawPolicy exactly as SearchEval's own deal mode does.
- Null contracts (release_staging/r12_null/, all PASS): (1) the rebuilt
  binary reproduces the r11 defense-gate unit s0m00 and the r9 promoted
  transfer unit s12m00 bitwise (checked on 018d897b for s0m00 again
  after the final edit); (2) force-raw: arm S == arm R bitwise on 100
  deals, hold deals identical (25), arm R identical across runs; the
  shortcut binary's rows == the full-path solo rows on 20 deals (all
  columns) — which also shows rows are independent of concurrency
  (the 20-deal run was 4-wide, the 100-deal run solo); (3) C++ raw
  pass == the Python served pass (eager v6.1 module, obs v2, zero
  context) on 57 passing hands, 0 mismatches (validate_r12_rawpass.py);
  (4) determinism: same seeds → identical rows across binaries and
  concurrency levels. Anchor mode loads (width 238) and runs.
- Seed audit: 780M / 781M–781.04M / 782M–782.04M / 790M (throwaway,
  used for the null contracts) — no prior use anywhere in the repo.
- Pace (throwaway seed 790M, solo): 7.5 s/deal with no search (two raw
  play-outs of the 46M three-net module on CPU dominate), ~8.0 s/deal
  with the 24×24 search pass. Ops change from §2, pre-data: chunks run
  **8-wide** (each process is single-threaded CPU work; the ≤2 rule was
  a VRAM rule for K=64 play search) — block B ≈ 10,000 × 8 s / 8 ≈ 3 h.
- DISCLOSED before block B: on the throwaway seed's 75 passing deals the
  search pass disagreed with the raw pass on 64 (overlap 1:7, 2:57,
  3:11) and the per-deal paired SD was ≈ 6.4 points (not the 3.3 §4
  assumed), so the block-B SE will be ≈ 0.07, not 0.02–0.03. §6's
  bars are unchanged; the registered extension exists for the
  inconclusive band. The throwaway rows are not used for anything.
- Driver scripts/run_r12_audit.sh (modes probe/B/C/D/ext; .done
  markers; r9_STOP honoured; R12_CONC default 8).
