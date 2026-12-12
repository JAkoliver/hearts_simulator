"use strict";
// Per-deal moon battery on brunotourwe/hearts-bench-findings (bench stage 5, "stopping"):
// the bench's own moonDeal task, run through its own worker pool, on the same 1,000 deals
// (root hb1/stage5) - but keeping every deal's row, so two engines can be compared deal by
// deal (stage 5 itself records totals only).
//
//   node scripts/bruno_bench_moon.js --bench <clone of hearts-bench-findings>/bench \
//        --registry equity_data/bruno_bench/registry.json --others perilune-v61 \
//        --out equity_data/bruno_bench/moon_perilune-v61.json [--deals 1000] [--jobs 6]
const fs = require("node:fs");
const path = require("node:path");

const arg = (k, d) => {
  const i = process.argv.indexOf(`--${k}`);
  return i >= 0 ? process.argv[i + 1] : d;
};
if (!arg("bench") || !arg("registry") || !arg("others") || !arg("out")) {
  console.error("usage: --bench <clone>/bench --registry <file> --others <engine> --out <file> [--deals 1000] [--jobs 6]");
  process.exit(2);
}
const bench = path.resolve(arg("bench"));
const { runPool } = require(path.join(bench, "lib", "pool.js"));
const registry = path.resolve(arg("registry"));
const others = arg("others");
const alone = arg("alone", "moon-attacker");
const deals = Number(arg("deals", 1000));
const jobs = Number(arg("jobs", 6));
const out = path.resolve(arg("out"));
const first = Number(arg("first", 0));

const t0 = Date.now();
const indices = Array.from({ length: deals }, (_, k) => first + k);
let last = 0;
runPool("moonDeal", { root: "hb1/stage5", alone, others }, indices, {
  jobs,
  registry,
  onProgress: (done, total) => {
    if (done - last >= 50 || done === total) {
      last = done;
      process.stderr.write(`${new Date().toISOString()} ${others}: ${done}/${total}\n`);
    }
  }
})
  .then((rows) => {
    const moons = rows.filter((r) => r.moon).length;
    const attempts = rows.filter((r) => r.attempted).length;
    const summary = { alone, others, root: "hb1/stage5", first, deals, moons, moonsPerDeal: moons / deals,
      attempts, seconds: (Date.now() - t0) / 1000, jobs };
    fs.writeFileSync(out, JSON.stringify({ summary, rows }, null, 1));
    console.log(JSON.stringify(summary));
  })
  .catch((e) => {
    console.error("FAILED:", e.message, e.engine ?? "");
    process.exit(1);
  });
