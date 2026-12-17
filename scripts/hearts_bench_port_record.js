"use strict";
// Mixed-field prereg check A1: record positions from Bruno Tourwé's own,
// unmodified referee (hearts-bench-findings @ 67b285e) with the answers of
// his original rules-bot, moon-attacker and search-bot (deadline disabled),
// for our ports (third_party/hearts_bench_ports/) to reproduce exactly (scripts/hearts_bench_port_fidelity.py).
//
// Tables: his rules-bot and moon-attacker plus a seeded random legal player
// (for position variety), half as single deals (target null), half as
// matches to 100 (true scores, so his score-aware rule M1 is exercised).
// His bots are called in-process through their exported decide functions.
//
// Usage: node scripts/hearts_bench_port_record.js <bench dir> <out.jsonl>
//        [--play 10000] [--pass 1000] [--search 2000] [--root perilune-port-a1]
const path = require("node:path");
const fs = require("node:fs");

const args = process.argv.slice(2);
const BENCH = path.resolve(args[0]);
const OUT = args[1];
const opt = (name, dflt) => {
  const i = args.indexOf(`--${name}`);
  return i === -1 ? dflt : args[i + 1];
};
const WANT_PLAY = Number(opt("play", 10000));
const WANT_PASS = Number(opt("pass", 1000));
const WANT_SEARCH = Number(opt("search", 2000));
const ROOT = opt("root", "perilune-port-a1");

const { playDeal } = require(path.join(BENCH, "lib/referee.js"));
const { derive, strongRng } = require(path.join(BENCH, "lib/seeds.js"));
const rulesBot = require(path.join(BENCH, "engines/rules-bot.js"));
const moonAttacker = require(path.join(BENCH, "engines/moon-attacker.js"));
const searchBot = require(path.join(BENCH, "engines/search-bot.js"));

const searchDecide = searchBot.makeDecide({ ...searchBot.DEFAULT_KNOBS, deadlineMs: Infinity });

function randomPlayer(view) {
  const rng = strongRng(derive(view.seed, "perilune-port-random"));
  if (view.phase === "pass") {
    const hand = view.hand.slice();
    for (let i = hand.length - 1; i > 0; i -= 1) {
      const j = rng.nextInt(i + 1);
      [hand[i], hand[j]] = [hand[j], hand[i]];
    }
    return { cards: hand.slice(0, 3) };
  }
  return { card: view.legal[rng.nextInt(view.legal.length)] };
}

const ENGINES = { rules: rulesBot.decide, moon: moonAttacker.decide, random: randomPlayer };
const PATTERNS = [
  ["rules", "rules", "rules", "rules"],
  ["rules", "moon", "rules", "random"],
  ["moon", "random", "rules", "rules"],
  ["random", "rules", "moon", "rules"],
  ["rules", "random", "random", "moon"]
];

const line = (name) => ({ name, ask: async (v) => ENGINES[name](v) });
const out = fs.openSync(OUT, "w");
const counts = { play: 0, pass: 0, search: 0, decisions: 0 };
let playSeen = 0;

function record(view) {
  if (view.phase === "play" && view.legal.length < 2) return;
  counts.decisions += 1;
  const isPass = view.phase === "pass";
  // Spread the sample over many deals: keep about 1 in 4 plays, 1 in 2 passes.
  const h = parseInt(derive(view.seed, "perilune-port-sample").slice(0, 8), 16);
  if (isPass ? counts.pass >= WANT_PASS || h % 2 !== 0 : counts.play >= WANT_PLAY || h % 4 !== 0) return;
  const row = { view, rules: rulesBot.decide(view), moon: moonAttacker.decide(view) };
  if (isPass) counts.pass += 1;
  else {
    counts.play += 1;
    // search-bot on every 5th recorded play position, until WANT_SEARCH.
    if (playSeen % 5 === 0 && counts.search < WANT_SEARCH) {
      row.search = searchDecide(view);
      counts.search += 1;
    }
    playSeen += 1;
  }
  fs.writeSync(out, `${JSON.stringify(row)}\n`);
}

async function main() {
  const t0 = Date.now();
  let game = 0;
  while (counts.play < WANT_PLAY || counts.pass < WANT_PASS) {
    const names = PATTERNS[game % PATTERNS.length];
    const seats = names.map((n) => ({ line: line(n), wantsFill: false, echo: false, name: n }));
    if (game % 2 === 0) {
      await playDeal({ dealSeed: derive(ROOT, "deal", game), dealer: game % 4, seats, onDecision: ({ view }) => record(view) });
    } else {
      const scores = [0, 0, 0, 0];
      for (let n = 0; scores.every((s) => s < 100) && n < 300; n += 1) {
        const deal = await playDeal({
          dealSeed: derive(ROOT, "match", game, "deal", n),
          dealer: (game + n) % 4,
          seats,
          scores: scores.slice(),
          target: 100,
          dealNumber: n,
          onDecision: ({ view }) => record(view)
        });
        deal.points.forEach((p, i) => { scores[i] += p; });
      }
    }
    game += 1;
    if (game % 50 === 0) console.log(`games ${game} play ${counts.play} pass ${counts.pass} search ${counts.search} ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  fs.closeSync(out);
  console.log(`done: games ${game} play ${counts.play} pass ${counts.pass} search ${counts.search} decisions ${counts.decisions} ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}

main().catch((e) => { console.error(e); process.exit(1); });
