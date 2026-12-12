# External moon check — Perilune on Bruno Tourwé's independent bench

Run 2026-12-12. A descriptive check on someone else's instrument, not a
registered gate of this project: it promotes nothing and changes nothing
served. Its analysis was fixed in writing before the v6.2 run
(equity_data/bruno_bench/PLAN.md).

## Why
Bruno Tourwé benchmarked Perilune v5 and v6.1 on an independent bench he
built to pick a bot for a family table ([hearts-bench-findings](https://github.com/brunotourwe/hearts-bench-findings),
[issue #1](https://github.com/JAkoliver/hearts_simulator/issues/1)). His
moon test found that a simple bot which tries to shoot the moon on every
deal succeeds on 39.2% of deals against three Perilune v5s and 20.5%
against three v6.1s. v6.2 (promoted 2026-12-12,
docs/exploiter_league_r13_results.md) was measured only against this
project's own attacker family, a selective search-based shooter and its
clones. His attacker is a different family, a short scripted bot. That
makes it a fair test of whether round 13's gain transfers.

## Method
- **Bench:** Bruno's repository at commit **67b285e** (MIT), unmodified:
  his referee and frozen rules (v1.1.0, classic Black Lady), his
  `moon-attacker`, his seed stream. The task is his stage 5 "stopping"
  setting: the attacker sits alone against three copies of the engine,
  1,000 deals from root `hb1/stage5`, and the lone seat rotates.
- **Adapter:** [scripts/perilune_bench_engine.py](../scripts/perilune_bench_engine.py)
  speaks his seat protocol (bench/PROTOCOL.md). Each request carries the
  seat's whole view. The adapter rebuilds a consistent world in
  Perilune's engine from it (the seat's own cards, the bench's made-up
  hidden hands, then a replay of the pass and the tricks), observes for
  the seat, and plays the network's argmax. That is the same decision
  path the live site uses. Single bench deals carry match scores 0 and
  "deal 0", and the adapter passes them through unchanged.
- **Per-deal rows:** his stage 5 records totals only. To compare two
  engines deal by deal, [scripts/bruno_bench_moon.js](../scripts/bruno_bench_moon.js)
  runs his own `moonDeal` task through his own worker pool and keeps
  every deal's row.
- **Networks (weights on the models-v1 release):**
  - v5 = 8a89da90 (`hearts_model_final.pth`)
  - v6.1 = 710c2102 (`hearts_ensemble_710c2102.pth`)
  - v6.2 = d6990fa1 (`hearts_ensemble_d6990fa1.pth`)

## Adapter checks (his bench's own stages, run before any moon row)
- **Stage 1 (rules agreement):** 40 self-play matches of four v6.1
  seats, 429 deals. On every play, Perilune's own legal-move set equalled
  the referee's (the bench compares them and stops on any difference);
  pass targets agreed; all four pass directions occurred.
- **Stage 2 (no peeking):** 1,000 positions. The answer never changed
  when the position was asked again or when the hidden hands were
  replaced by a different made-up fill. The bench's own honesty checks
  were clean.

Reports: equity_data/bruno_bench/adapter_stage1.json, adapter_stage2.json.

## Results

| Three of | Bruno's published | This run | Attacker attempts stopped |
|---|---|---|---|
| Perilune v5 | 392 / 1,000 | **392 / 1,000** | 40.2% |
| Perilune v6.1 | 205 / 1,000 | **205 / 1,000** | 68.8% |
| **Perilune v6.2** | — | **165 / 1,000** | **74.7%** |

**Reproduction:** both of his Perilune figures match to the deal. His
v5 figure was measured under rules v1.0.0 and this public copy is
v1.1.0. As he reported for v6.1, the count is the same under both.

**v6.2 vs v6.1**, same 1,000 deals, paired by deal:
- The attacker shot on 142 deals against both.
- 63 deals were conceded by v6.1 only, and 23 by v6.2 only.
- Exact one-sided McNemar test: **p = 9.4 × 10⁻⁶** (pre-specified,
  α = 0.05).
- Moons conceded fall by 20% (205 → 165). Round 13's in-house gate
  measured 18% against the search attacker.

Verdict: equity_data/verdicts/bruno_bench_moon_v62_vs_v61.json. Per-deal
rows: equity_data/bruno_bench/moon_perilune-{v5,v61,v62}.json.

## Reading
- Round 13's moon-defense gain transfers to a second, scripted attacker
  family. Its size there (−20%) matches the in-house measurement (−18%).
- Moon defense is still Perilune's weak spot on this bench. At 16.5%,
  v6.2 still concedes more than every other engine he measured: his
  rules bot 12.8%, his search bot 10.6%, xinxin 8.4% (his published
  figures, not rerun here). It also still trips his 10% flag.

## Limits
- One scripted attacker, not a human and not a selective shooter.
- Only the moon test was rerun. His head-to-head, pass and speed figures
  were not.
- A 16-deal v6.1 pilot (deals 0–15) tested the driver before the
  analysis plan was written. The first full v6.1 attempt failed at
  start-up (Windows page file exhausted by too many engine processes;
  no rows were produced) and was rerun alone.

## Rerun it
1. Clone his repository and check out 67b285e (Node 20+, no other
   dependencies). Download the three checkpoints from the
   [models-v1 release](https://github.com/JAkoliver/hearts_simulator/releases/tag/models-v1).
2. Copy equity_data/bruno_bench/registry.example.json and fill in the
   `<python>`, `<hearts_simulator>` and `<weights>` placeholders. The
   `SYSTEMROOT` / `SystemDrive` entries are for Windows: the bench gives
   each engine a bare environment, and without `SystemDrive` Windows
   writes a stray `%SystemDrive%` cache folder into the working directory.
3. Per engine:
   `node scripts/bruno_bench_moon.js --bench <clone>/bench --registry <your registry> --others perilune-v62 --out moon_perilune-v62.json --jobs 6`.
   About 20 minutes per engine at 6 workers on a Ryzen 7 7800X3D.
   Each engine process reserves ~1.15 GB of memory (PyTorch), and every
   game starts three, so keep workers × 3 well inside your page file and
   run one engine at a time.
4. His adapter checks: `node bench.js stage1` / `stage2 --engines
   perilune-v61 --registry <your registry> --label <run>` from his
   `bench/` folder.
