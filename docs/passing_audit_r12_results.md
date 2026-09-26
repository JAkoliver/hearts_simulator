# Round 12 — passing-domain audit: results (written 2026-09-26 before narrative interpretation)

Prereg: docs/passing_audit_r12_prereg.md (signed 2026-09-21; freeze
record §11; no amendment used). Instrument: SearchEval `--pass-audit`
(binary 018d897b), champion of record v6.1 (trace 85ee0851) playing all
seats; oracle = flat pass search on the champion's 556 match trace
(3a2abd36), 24 candidates × 24 determinizations, round-points objective.
Full speed, 8-wide. Pace probe (block A, 100 deals, solo): 868 s = 8.7
s/deal. Block B 10,000 deals 3 h 40 m; block C 1,000 deals 34 min;
block D 10,000 deals 1 h 45 m. Every chunk rc 0; no pause.

## Primary (block B, self-play field; n = 7,520 passing deals of 10,000)

**Δ = arm S − arm R (search pass − raw pass), audited seat, points per
passing deal: +0.364 (SE 0.077), t = 4.76, p = 2×10⁻⁶; LB95 +0.238,
UB95 +0.490.** Positive = the SEARCH pass is worse.

| registered rule | condition | value | result |
|---|---|---|---|
| BUILD | Δ ≤ −0.05 and UB95 ≤ −0.03 | +0.364 / +0.490 | no |
| CLOSE | LB95 > −0.05 | +0.238 | **yes** |

**Verdict: CLOSE.** The champion's raw pass beats the search
re-ranking of its own proposals by about a third of a point per passing
deal. The extension clause is not triggered.

Secondaries (block B): disagreement rate 70.3% (overlap 0: 21, 1: 685,
2: 4,577, 3: 2,237 — the two passes usually share two cards); Δ given
disagreement +0.518 (SE 0.109); by direction left +0.32 / right +0.37 /
across +0.40; the other three seats gain −0.29 in total when the
audited seat search-passes (the loss is paid to the table, not
redistributed noise); moons: audited seat 62 (R) vs 61 (S), table 204
vs 215; per-deal paired SD 6.64.

## Block C — oracle self-agreement (1,000 deals, second search seed; null contract 5)
Two seeds of the same oracle choose the same 3-card pass on **25.1%** of
passing deals (overlap 0: 3, 1: 109, 2: 451, 3: 189); their paired value
Δ(S₁ − S₂) = +0.39 (SE 0.26, t = 1.47) — **null contract 5 PASS**
(|t| < 2.6). The second oracle seed agrees with the raw pass on 31.9% of
deals, about the same rate as the first (29.7%) — the oracle is not biased
toward or away from the raw pass; it is noisy around it.

## Block D — anchor field (v3-m7 in the three other seats; secondary)
Δ = +0.185 (SE 0.070), t = 2.63, LB95 +0.069 — same sign as the primary;
Δ given disagreement +0.263. Against weak opponents the search pass costs
about half of what it costs in self-play. Audited-seat moons 37 (R) vs
51 (S): the search pass shoots more against weak opponents.

Verdict JSON: equity_data/verdicts/r12_passing_audit.json (rows:
equity_data/passing_r12/{B,C,D}/c*.csv).

## What the registered readings say (prereg §7)
- **"CLOSE: the champion already passes about as well as search
  re-ranking of its own proposals can; passing headroom, if any, lies
  outside the policy's candidate set … recorded and not pursued now.
  Round 12′ falls back to the threat-state search bank."** — APPLIES,
  and more strongly than the clause anticipated: the oracle is not
  merely no better, it is measurably WORSE than the raw pass (4.8 SE),
  in both fields.
- The block-C reading explains why: with 24 determinizations per pass
  the oracle picks the same combo only one time in four across seeds —
  it is a noisy estimator of pass value, and the champion (distilled
  from many such searches during its training) is the smoother
  estimate. Imitating this oracle would teach the champion its noise.
- Block D agrees in sign (no field-dependence warning).
- Not established by this round: whether a much stronger pass search
  (hundreds of determinizations, or a learned pass value) beats the
  raw pass — that is a different oracle and was out of scope (§8).
  Recorded as an open sub-question, not pursued now.
- Nothing served changes; no claim about human opponents.

## Threats to validity
- The oracle re-ranks only the policy's own 24 proposals with the
  champion as rollout policy: a CLOSE closes "imitation of flat 24×24
  pass search", not passing in general (§8, as registered).
- Deal-level with zero match context (no near-100 passing).
- The per-deal SD (6.6) was about twice the prereg's assumption (3.3);
  disclosed in the freeze record before block B ran; the bars were
  unchanged and the result is far from either bar.
- The throwaway seed and the pace probe were seen before block B (both
  leaned the same way); they were not used and could not have changed
  the registered rule.

## Artifacts
equity_data/passing_r12/{probe,B,C,D}/ (rows, unit logs, .done);
equity_data/verdicts/r12_passing_audit.json; analyze_r12_audit.py;
scripts/run_r12_audit.sh; validate_r12_rawpass.py; release_staging/
r12_null/ (null-contract runs, untracked).
