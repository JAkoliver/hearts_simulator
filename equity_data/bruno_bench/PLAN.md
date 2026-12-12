# External moon check on Bruno Tourwé's bench — analysis fixed before the v6.2 run

Written 2026-12-12, after the adapter checks and before any v6.2 deal was
played. Descriptive external check, not a registered gate; nothing here
changes a promotion.

Instrument: brunotourwe/hearts-bench-findings @ 67b285e (clone at
E:\hearts_bench_bruno, MIT), stage 5 "stopping" task (moonDeal): the bench's
moon-attacker alone against three copies of the engine, root hb1/stage5,
deals 0..999, the bench's own worker pool (scripts/bruno_bench_moon.js keeps
per-deal rows). Engine: scripts/perilune_bench_engine.py (raw network, the
site's decision path), registry equity_data/bruno_bench/registry.json.

Adapter checks passed before any moon row: bench stage 1 on v6.1 (40
self-play matches, 429 deals, Perilune's legal set == the referee's on every
play, pass targets agree); bench stage 2 on v6.1 (1,000 positions, answer
unchanged under re-ask and under different hidden fills).

1. Reproduction (calibrates the adapter against Bruno's published table):
   v6.1 = 205/1000 published (rules v1.0.0 and v1.1.0 gave the same count;
   this public copy is v1.1.0). v5 = 392/1000 published under v1.0.0, so a
   small difference there is allowed for by the rules version. Default
   match-context mode `zero`; if v6.1 does not reproduce, the `dir` mode is
   tried once and both are reported. Whichever mode reproduces v6.1 is the
   mode used for v6.2; if neither does, the comparison below is still
   paired and internally valid but is NOT reported as comparable to
   Bruno's table.
2. Comparison: v6.2 vs v6.1, the same 1,000 deals, paired by deal index.
   Primary: exact one-sided McNemar (binomial on the discordant deals:
   deals where exactly one of the two concedes a moon), H1 = v6.2 concedes
   fewer, alpha 0.05. Reported: both counts, the discordant split, p, and
   the attacker's attempts-stopped share for each.
3. Reading: v6.2 fewer at p < 0.05 -> round 13's gain transfers to a second,
   scripted attacker family. Not significant -> recorded as "no transfer
   detected on this attacker at n=1,000"; with the expected effect size the
   test is weakly powered, and that is said next to the result.
