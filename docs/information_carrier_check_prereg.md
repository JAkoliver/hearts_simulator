# Information carrier check — pre-registration (SIGNED)
# On the T0 audit's hot bins, does a student that is GIVEN the features play better than the champion, and is that because of the features?

Drafted 2026-12-13. **SIGNED by the user 2026-12-13 13:34 PST** ("sign
it"). Nothing ran before signature. House rules
bind (docs/experiment_rules.md): halt-default, one pre-unblinding
amendment, durations from docs/speed_ledger.md only, preflight + the
user's mode before every launch. Champion of record: v6.2 (d6990fa1),
whose default net 8a89da90 plays ~95% of decisions.

**Origin.** The T0 information audit (docs/information_audit_t0_prereg.md,
results docs/information_audit_t0_results.md, 2026-12-13) read **O1**:
the search judge finds +0.00384 equity per decision of headroom in the
champion's ordinary play (UB95 0.0043), concentrated in two hot bins —
**leads** (27% of decisions, 53% of the loss) and **Q♠ in own hand**
(16%, 39%) — and the probes linked to those bins were not "decoded"
(B5 absent, B4 partial). T0 §5 names the next step: "a T1-style check
under its own prereg (does an existing obs-v2 student that carries the
feature, arm a or arm b, beat the champion on that bin by the same
judge?)". This is that check. The name "T1" is avoided here because the
v6 postmortem's T1 (the perfect-information ceiling) and round 5's T1
(student defense) are different experiments.

**Why the O1 is weak, and why this check is the test of it.** T0's
results record, before Part B was scored, that the linked probes say
little at the hot bins' own states: at a lead the current trick (B5) is
empty, and when Q♠ is in one's own hand its location (B4) is in the
input. The losses may be lookahead (the champion has the facts and
plans poorly with them), not information. A direct test exists: if
students that are handed the information explicitly do no better than
students without it on exactly these states, by the same judge, the
information reading fails.

**Prior runs checked (2026-12-13).** No student has been compared with
the champion by the search judge on ordinary (D) states. Round 12′
judged arm a and B1 on GATED states only (docs/threat_bank_r12b_results.md).
Round 5's T1 compared arms b and c on moon defense and paired match
strength, not by the judge (b out-defended c by ~4 SE; paired strength
b − c −0.246/deal, SE 0.103). The v6 Stage-3 screens put every student
behind the champion in match play: a +0.828, b +0.628, c +0.594 points
per deal (SE ~0.15). Closed routes stay closed: additive adapters on
8a89da90, match-PPO from the distills, scale without data.

## 1. Frozen objects
- **Champion:** 8a89da90 (Hall_of_Fame/hearts_model_milestone_
  1785322724.pth). Its action per state is the recorded `act_champ`
  (verified against Python on 200 states by T0 null contract 3).
- **Arm a:** a9653255 (v6_stage3/arma_lr1e-4.ep3.pth), HeartsNetV6
  19.37M, obs v2 + seat tokens + aux heads; tier 1 of v6.1/v6.2. Its
  action per state is the recorded `act_arma` (from trace 6971d311),
  verified by null contract 1 below.
- **Arm b:** 8b1d1551 (v6_stage3/armb_lr3e-4.ep4.pth), v5-M
  architecture on obs v2 + aux heads.
- **Arm c:** 8fc48fe9 (v6_stage3/armc_lr3e-4.ep2.pth), v5-M
  architecture on obs v1 (the first 556 inputs), same bank, same recipe,
  same seed as arm b. The b/c pair is round 5's T1 pair.
- **All three students imitate the same teacher:** the deployed flat
  searcher at standard config, on the v6 bank (docs/v6_prereg.md stage
  2). The judge here is that searcher's match-aware successor. This is
  the central confound (§4): a student can look good BY THIS JUDGE
  because it imitates the judge's family, without any help from the
  information. Arm c has the same teacher and recipe as arm b but not
  the obs-v2 features, so **b − c isolates the information**; arm a has
  no such twin.
- **States and judge values:** T0 Part A's records, equity_data/
  t0_audit/partA/u000–u047.tbk (SearchEval 21de1c85; K = 256, two
  independent seeds per state; every legal card carries a finite judge
  value in both seeds — checked on 2,680 records, 2026-12-13). **No new
  search is run.** The stored obs is the full 882-dim obs v2.
- **Bins:** T0's D stratum (gate_lo off; 10,234 states) and its two hot
  bins, recomputed with t0_audit.py's `features()` (md5 ada3b838):
  **LEAD** (position in trick = lead; 2,760 states) and **QS-HAND**
  (Q♠ status = in own hand; 1,608 states). The bins can overlap (a lead
  while holding Q♠); the overlap is reported. **REST** = D minus the bin,
  per bin.

**Outcome-blindness.** The records exist. No student's action has been
compared with the judge's values on any Part A state; the analysis
script is unwritten. `act_arma` has not been read by any analysis of
these files.

## 2. Quantities
For state s and policy x ∈ {a, b, c}, a_x(s) is x's argmax over the
legal cards (arm a: the recorded act_arma; arms b and c: computed by
forward pass on the stored obs, §3). Q̄(s, card) is the judge's value
averaged over the two seeds. Because no policy's choice depends on the
judge's noise, no cross-fitting is needed.
- **Student advantage** Δ_x(s) = Q̄(s, a_x) − Q̄(s, act_champ). Zero
  where the student picks the champion's card.
- **Information contrast** I(s) = Q̄(s, a_b) − Q̄(s, a_c) = Δ_b − Δ_c.
- Per bin: mean Δ_a, Δ_b, Δ_c and mean I, each with an SE clustered by
  match (t0_audit.py's `cmean`). Agreement rate of each arm with the
  champion, and of b with c, reported alongside.
- **Specificity** (informs): I(bin) − I(REST) and Δ_x(bin) − Δ_x(REST),
  SE by match-cluster bootstrap (2,000 resamples, seed 20,261,214).
  Information that matters to THESE bins should make I larger there
  than elsewhere.

## 3. Instrument and null contracts
Forward passes only: arms b and c are built with v6_distill.build_net
and fed the stored float obs (arm b the 882 dims, arm c the first 556),
which is how the ensemble feeds its nets at play time. As a disclosed
robustness figure, the same argmaxes are also computed on obs
re-quantised to the bank's u8/255 encoding, the input the students were
trained on; their agreement rate with the float-fed argmaxes is
reported, not used.

Null contracts, all required before any Δ is computed:
1. **Arm a:** on 200 D states (fixed seed), the Python argmax of
   a9653255 on the stored obs equals the recorded act_arma (0
   mismatches; exact float ties counted and reported).
2. **Arms b and c load correctly:** scoring each on the v6 bank holdout
   with the build used here reproduces its recorded Stage-3 holdout
   teacher-match (v6_stage3/armb_lr3e-4.json epoch 4, armc_lr3e-4.json
   epoch 2) within 0.001.
3. **Bins reproduce T0:** recomputed membership gives D 10,234, LEAD
   2,760 and QS-HAND 1,608.
4. **Judge coverage:** every chosen card (all four policies, all D
   states) has a finite judge value in both seeds.

## 4. The reading (registered before data)
**Primary tests.** Holm–Bonferroni, one-sided, family-wise α = 0.05,
clustered z from §2:
- *Carrier family (4 tests):* Δ_a and Δ_b > 0 on LEAD and on QS-HAND.
  "Arm x beats the champion on the bin" = that test rejects.
- *Information family (2 tests):* I > 0 on LEAD and on QS-HAND.
  "The information helps on the bin" = that test rejects.

**Outcomes, per bin:**
- **R1 — carrier found:** a student beats the champion on the bin AND
  the information helps there. The bin becomes a candidate DOMAIN for
  the gated-ensemble route (program §4.3). Next: a specialist/router
  prereg for that domain, judged by match play (non-inferiority plus
  strength), never by this judge alone.
- **R2 — a student is better, but not because of the information:** a
  student beats the champion on the bin and I is not > 0. The likeliest
  cause is the students' imitation of the judge's family (§1). No
  information route is supported. Any proposal to route the bin to a
  student must then rest on match-play evidence, because this judge is
  partial to its own family.
- **R3 — the information helps, but no student carries it well
  enough:** I > 0 and no student beats the champion. The information
  has value in this domain, but every existing student is too weak
  overall (Stage-3 screens: 0.6–0.8 points/deal behind). Next is the
  user's choice: the joint adapter + anchored trunk fine-tune route (T0
  §5's alternative), or a stronger carrier.
- **R4 — closed:** no student beats the champion and I is not > 0. On
  this bin, handing a student the information does not move its play
  by this judge. The O1 reading of T0 fails for the bin and the loss
  reads as lookahead.

**If R4 holds on both bins**, T0 is re-routed to O2's next step (the
perfect-information ceiling or a new signal source; user's choice), and
the information route is closed for ordinary play under the current
feature set.

**Specificity** (informs, never decisive): I(bin) > I(REST) supports
the reading that these bins are where the information matters;
I(bin) ≈ I(REST) > 0 says the information helps everywhere a little,
not specifically here.

## 5. What this check cannot say
- It is the judge's opinion. The champion's lineage and all three
  students were distilled from the judge's family, so agreement with the
  judge is partly agreement with the teacher. b − c controls for this
  between b and c; it cannot for arm a or for the champion.
- Arm b and arm c are one training seed each. A b − c difference could
  be a seed effect; round 5's b − c strength contrast (2.4 SE) is the
  only replication available.
- The bins were selected on the champion's judged loss (T0). With 2,760
  and 1,608 states per bin and selection over nine axes, the selection
  bias on Δ is small. I does not involve the champion's value and is
  free of it.
- A student "beating the champion on a bin" says nothing about the
  whole match. Routing a domain changes what states follow, and only
  match play measures that (R1 sends it there).
- D states only. Gated states were round 12′'s subject.

## 6. Cost
Forward passes of three nets over ≤ 21,750 stored records, plus
null contract 2's holdout scoring (80,220 records per arm). No ledger
row covers this; T0 Part B's comparable work (champion forward on
268k records + 31 probe fits) took 70 s. A timing-only pilot quotes it
before launch.

## 7. Execution
0. USER SIGNS → freeze record: analysis script md5, arm md5s, null
   contract results.
1. Write the analysis script; run null contracts 1–4 (any failure
   halts).
2. One run → readout (R1–R4 per bin) → results doc.

## Signature
Signed: the user, 2026-12-13 13:34 PST ("sign it"), on the draft as
presented: students fed the stored float obs (u8 re-quantised figure
reported, not used), single training seed per arm stated as a limit.
Freeze record (analysis script md5, arm md5s, null contract results)
follows in §8 before any Δ or I is computed.

## 8. Freeze record (2026-12-13 13:38 PST, before any Δ or I is computed)
- **Analysis script:** carrier_check.py, md5 5b523c24. It imports
  t0_audit.py (`load_pairs`, `features`, `cmean`; ada3b838) and
  v6_distill.py (`build_net`, `eval_holdout`). Device: CUDA, fp32, no
  TF32; process BELOW_NORMAL. Preflight (vecprobe, mode "low priority")
  OK.
- **Arms (md5-checked at load):** a a9653255, b 8b1d1551, c 8fc48fe9.
- **Implementation details fixed here:**
  1. State identity across seeds: seed A's record supplies obs, mask,
     act_champ and act_arma. Both seeds' records are byte-identical in
     those fields on all 10,234 D states.
  2. Argmax over masked logits; exact top-logit ties are counted (0 for
     arms b and c on D; 0 in null contract 1).
  3. The u8 robustness input is round(obs × 255) / 255.
  4. One-sided p = Φ(−z) with z = mean / clustered SE. Holm runs within
     each family; an undefined SE counts as p = 1.
  5. Per bin the outcome is mechanical: carrier = either Δ test on the
     bin rejects; information = the I test on the bin rejects; then
     R1/R2/R3/R4 as in §4.
  6. Specificity bootstrap: multinomial cluster weights over the 384
     match clusters, 2,000 resamples, seed 20,261,214; bin − REST of
     the cluster-weighted means; SE and 2.5/97.5% quantiles reported.
  7. The run refuses unless the null-contract JSON says all pass and
     the four action vectors hash to the same md5 (9349ea42).
- **Null contracts, run 13:37 PST (equity_data/carrier_check/nulls.json,
  md5 684ea7b5; 13.4 s in all), all PASS:**
  1. Arm a: 200 D states (seed 0), 0 mismatches with act_arma, 0 ties.
  2. Holdout 80,220 records from 768 bank files. Arm b reproduces
     0.64186 vs recorded 0.64192 (−0.00006); arm c 0.62964 vs 0.62957
     (+0.00007).
  3. D 10,234, LEAD 2,760, QS-HAND 1,608; LEAD ∩ QS-HAND 610.
  4. 0 non-finite judge values at any chosen card (champion, a, b, c),
     both seeds; every b and c argmax is legal.
- **Timing quote for the run:** the null run did every forward pass the
  run needs (plus the holdout scoring) in 13.4 s; the run adds the u8
  re-pass and the bootstrap. Quote: under 1 minute.
- Outcome-blind: the null run computed no judge value at any student's
  card beyond the finiteness check; no Δ, I or agreement rate has been
  printed.
