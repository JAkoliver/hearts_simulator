"use strict";
// Test vectors for third_party/hearts_bench_ports/v8math.py: node's own Math.log, Math.exp and
// x ** 2 on a fixed pseudo-random set of doubles, written as hex bit patterns.
// Usage: node scripts/hearts_bench_port_mathvec.js <out.json>
const fs = require("node:fs");

const buf = new DataView(new ArrayBuffer(8));
const hex = (x) => {
  buf.setFloat64(0, x);
  return buf.getBigUint64(0).toString(16).padStart(16, "0");
};
let s = 0x9e3779b9 >>> 0;
const rnd = () => {
  s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
  return s / 4294967296;
};
const out = { log: [], exp: [], sq: [] };
for (let i = 1; i <= 64; i += 1) out.log.push([hex(i), hex(Math.log(i))]);
for (let i = 0; i < 200000; i += 1) {
  const a = Math.exp((rnd() - 0.5) * 120) * (1 + rnd());
  out.log.push([hex(a), hex(Math.log(a))]);
  const b = (rnd() - 0.9) * 800;
  out.exp.push([hex(b), hex(Math.exp(b))]);
  const c = -rnd() * rnd() * 60;
  out.exp.push([hex(c), hex(Math.exp(c))]);
  const d = rnd();
  out.sq.push([hex(d), hex(d ** 2)]);
}
for (const v of [0, -0, 1e-310, 5e-324, 2.2250738585072014e-308, 1e308, Infinity]) out.log.push([hex(v), hex(Math.log(v))]);
for (const v of [0, -0, 1e-30, -1e-30, 709.7, -745.1, 0.34, -0.34, 0.5, -1.04, 1.04, -Infinity, Infinity]) out.exp.push([hex(v), hex(Math.exp(v))]);
fs.writeFileSync(process.argv[2], JSON.stringify(out));
console.log(`log ${out.log.length} exp ${out.exp.length} sq ${out.sq.length}`);
