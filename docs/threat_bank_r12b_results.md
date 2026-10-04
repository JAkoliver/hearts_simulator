# Round 12′ — threat-state search bank: results (written 2026-10-03 before narrative interpretation)

Prereg: docs/threat_bank_r12b_prereg.md (signed 2026-09-26; Amendment 1:
bank K = 256; freeze records §12/§14; stage records §13/§15).
Comparator: v6.1 (710c2102). Judge: the served match-aware flat
searcher (3a2abd36 + efdfee07). No battery was run; nothing served
changes; the champion of record remains v6.1.

## Stage 0 — oracle calibration (510 states, 2 seeds per K) — GO
Preference self-agreement (specialist vs champion, |gap| > 1 SE in a
seed): K64 0.885 (78 pairs), K256 0.945 (91), K1024 0.950 (121); argmax
self-agreement 0.55 / 0.62 / 0.73. Rule → K* = 64; amended to 256 for the
bank (P2 target noise; disclosed post-stage-0).

## Stage 1 — the bank
23,082 gated states judged at K = 256 (15,705 from clone-shooter
matches); train 21,635 / holdout 1,447; one user pause, no data lost
beyond two in-flight units; all null contracts pass.

## Stage 2 — products and screens

**P1, the search-judged router** (label: the searcher rates B1's action
above the champion's by > 1 SE; positive rate 11%): holdout AUC **0.59**.
Equity per gated holdout state relative to "the champion plays":

| who plays | equity |
|---|---|
| always B1 | −0.0027 |
| confidence threshold at v6.1's tier-2 volume | −0.0010 |
| P1 at the same volume | −0.0006 |
| P1 at 75 / 50 / 25% of tier-1 volume | −0.0020 / −0.0011 / −0.0003 |
| confidence at 75 / 50 / 25% | −0.0016 / −0.0011 / −0.0005 |
| oracle ceiling (fire iff B1 truly gains) | +0.0022 |

**P2, the search-distilled specialist** (init B1; confidence-weighted
KL; τ ∈ {0.0057, 0.0019} × 2 seeds × 4 epochs = 16 snapshots): holdout
equity captured by the net's argmax rose from B1's −0.0027 to between
−0.0008 and +0.0004 (the searcher's own argmax: +0.0052); agreement with
the searcher's argmax 0.38 → 0.42–0.45; **holdout entropy 1.23–1.37 on
every snapshot vs the registered cap 1.0 (B1: 0.77)**. By the registered
selection rule no P2 snapshot was eligible → **cells B and C were not
built.**

**Cells screened** (census thetas 0.058 / 0.143 / 0.313 for 75/50/25%
of tier-1 volume; cell A = champion + B1 behind the learned router, no
arm-a tier):

| module | clone defense vs v6.1, sel v2 / sel v1 (SE 0.03) | D (≤ −0.15 both) | cost vs v6.1, /deal, n=10,000 paired | C (≤ +0.030) |
|---|---|---|---|---|
| A75 | −0.217 / −0.230 | ✓ | **+0.107 (SE 0.033)** | ✗ |
| A50 | +0.015 / +0.005 | ✗ | not measured (registered) | — |
| A25 | +0.341 / +0.344 | ✗ | not measured | — |

**No eligible module. Per §5 the round closes with these numbers; no
battery, no promotion.** Verdicts: equity_data/verdicts/
r12b_stage0_readout.json, r12b_p2_selection.json,
r12b_stage2_frontier.json.

## What the registered readings say (prereg §7)
- Not "stage 0 halt": the searcher IS a self-consistent judge of
  specialist-vs-champion at K ≥ 64. But what it consistently says is
  that the routable upside is small (+0.002 equity per gated state at
  the oracle ceiling) and that B1's actions are, on average, slightly
  WORSE than the champion's in match equity (−0.003).
- "Routing by judgment beats routing by confidence": directionally yes
  on holdout (P1 loses less than the confidence threshold at three of
  four matched volumes) but the differences are a few 10⁻⁴ of equity and
  P1's AUC is 0.59 — not a usable router; cell A's frontier is the r11
  exposure/cost trade-off again (more B1 → more clone defense, more
  cost; A75's +0.107/deal is E100's cost), with the arm-a tier's
  defense lost at lower volumes.
- P2: imitation of the searcher's action values moved the specialist
  toward the CHAMPION's equity (captured ≈ 0) and flattened its policy;
  it did not approach the searcher's own +0.005. The registered entropy
  cap excluded every snapshot, so P2 was never screened on the played
  instruments — recorded as such, not as a played-defense failure.
- The tension the prereg registered as a threat is now measured: by the
  flat searcher's match-equity judgment B1's tier costs equity, while on
  the defense gate (search SEL attacker) that tier cut moons conceded by
  17% (r11). The searcher's rollouts play every seat with the champion
  policy and so do not price a deliberate shooter — its judgment and the
  moon-defense objective diverge on exactly the states this program
  cares about.
- Closed by this round: flat-search-as-judge (K ≤ 1024, champion
  rollouts) as a source of router labels or specialist targets for moon
  defense. Not closed: an oracle whose rollouts include a shooting
  opponent model (e.g. the SEL shooter as the rollout policy of the
  threatening seat), which would be a new proposal.

## Threats to validity
- The P2 entropy cap (1.0) was fixed at the freeze from one smoke run;
  it removed all 16 snapshots. Argmax play is what the instruments
  measure and entropy is only a health guard, so the cap may have been
  stricter than necessary — but P2's captured equity (≈ 0 vs the
  searcher's +0.005) gave no positive reason to expect a defense gain,
  and the rule was fixed before the bank was read.
- Bank states come from clone-shooter and self-play matches, judged by
  a searcher that does not model the shooter; labels are therefore
  about ordinary equity, not about stopping a committed attacker.
- Holdout = 4 units (1,447 states): the equity table's entries are
  small differences with SEs of order 10⁻³; signs, not magnitudes, are
  the reading.
- Cell A removes the arm-a tier by construction (the registered label
  is specialist-vs-champion); a learned router ON TOP of v6.1's two
  tiers was not a registered cell.

## Artifacts
equity_data/threat_bank/{stage0,bank_K256}/ (judged records),
p1.{pth,json}, p2_t{a,b}_s{1,2}.{json,epN.pth}, census.json, cells/,
vecprobe_*.{json,csv}, strength_A75_u{0,1}.{json,npy}, stage2.log;
tooling: search_eval.cpp --threat-bank, threat_bank.py,
make_r12b_diag_trace.py, r12b_router.py, r12b_distill.py,
r12b_census.py, assemble_r12b_candidate.py, scripts/run_r12b_bank.sh,
scripts/r12b_stage2.py.
