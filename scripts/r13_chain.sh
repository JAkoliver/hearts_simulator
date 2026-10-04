#!/bin/bash
# League r13 battery chain (docs/exploiter_league_r13_prereg.md §3.4, as signed:
# extension UNCONDITIONAL, one pooled gate test at the end).
#   ref -> E50's first unit -> gate-fires -> E50 on the r11 gate shards -> NI
#   -> [NI fail: HALT] -> fresh shards for E50 and v6.1 -> gate verdict.
# Resumable: every stage skips completed units/chunks. HALT-DEFAULT.
#   bash scripts/r13_chain.sh "full speed"     (or "headroom 0.25")
cd "$(dirname "$0")/.."
MODE=${1:?mode}
R=equity_data/exploiter_r13; mkdir -p $R/ni_chunks; L=$R/chain.log
if [ "$MODE" = "full speed" ]; then export HEARTS_NO_LOWPRI=1; else export HEARTS_HEADROOM=${MODE#headroom }; fi
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $L; }
pre() { python scripts/r9_preflight.py --stage "$1" --mode "$MODE" >> $R/preflight.log 2>&1 || { say "HALT: preflight refused before $2"; exit 2; }; }
say "CHAIN_START mode=$MODE"
pre searchsel ref; bash scripts/run_r13_gate.sh ref || { say "HALT ref"; exit 1; }
if [ ! -f $R/fires.ok ]; then
  pre searchsel fires
  # E50's first unit only, then the check
  if [ ! -f $R/gate_e50/s0m00.done ]; then
    mkdir -p $R/gate_e50
    build/Release/SearchEval.exe --search-model hearts_ai_search_match.pt --equity-model hearts_equity.pt \
      --opponent-model equity_data/exploiter_r11/r11_E50_ensemble_882.pt --shooter sel --pass-search --k 64 \
      --matches 1 --seed 720260806 --cuda --out $R/gate_e50/s0m00.csv --tricks-out $R/gate_e50/s0m00.tricks.csv \
      > $R/gate_e50/s0m00.log 2>&1 && echo "720260806 $(date +%s)" > $R/gate_e50/s0m00.done
  fi
  python analyze_r13.py fires >> $R/fires.log 2>&1 || { say "HALT gate-fires FAILED"; exit 1; }
  touch $R/fires.ok; say "gate-fires PASS"
fi
say "STAGE e50 START"; pre searchsel e50
bash scripts/run_r13_gate.sh e50 || { say "HALT e50 gate incomplete"; exit 1; }
say "STAGE e50 DONE"
if [ ! -f equity_data/verdicts/r13_E50_ni_n6400.json ]; then
  say "STAGE NI START"; pre cpu ni
  [ -f $R/ni_seed.txt ] || date +%s > $R/ni_seed.txt
  python -u scripts/run_match_gate.py --cand equity_data/exploiter_r11/r11_E50_ensemble.pth \
    --base equity_data/exploiter_r11/r11_E25_ensemble.pth --matches 6400 --workers 128 --procs 8 \
    --seed "$(cat $R/ni_seed.txt)" --chunk-dir $R/ni_chunks --json equity_data/verdicts/r13_E50_ni_n6400.json \
    > $R/ni.log 2>&1 || { say "HALT NI run failed"; exit 1; }
  say "STAGE NI DONE"
fi
python analyze_r13.py ni > $R/ni_verdict.log 2>&1 || { say "HALT: NI FAIL (extension not run, gate rows not read)"; exit 3; }
say "NI PASS"
for M in ext_e50 ext_v61; do
  say "STAGE $M START"; pre searchsel $M
  bash scripts/run_r13_gate.sh $M || { say "HALT $M incomplete"; exit 1; }
  say "STAGE $M DONE"
done
python analyze_r13.py gate > $R/gate_verdict.log 2>&1; rc=$?
say "GATE verdict rc=$rc (0 = pass)"
say "CHAIN_DONE"
