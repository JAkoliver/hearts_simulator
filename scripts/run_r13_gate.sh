#!/bin/bash
# League r13 SEL defense gate driver (docs/exploiter_league_r13_prereg.md §3.1).
# One SearchEval match per process (the r9/r11 convention), <= R13_CONC
# concurrent (default 2), .done markers, r9_STOP honoured, resumable.
# Modes:
#   ref      : ONE match, v6.1 trace, shard 0 match 0 (seed 720260806) -> gate_ref/
#              (must reproduce E25's r11 row bitwise: engine + convention check)
#   e50      : E50 trace on the r11 gate shards 0,1,4..11 x 32 (seeds 720260806 +
#              s*1e6 + mi*1000) -> gate_e50/   (paired vs E25's r11 rows)
#   ext_e50  : E50 trace on 8 FRESH shards x 32 (seeds 850000000 + j*1e6 + mi*1000)
#   ext_v61  : v6.1 trace on the same 8 fresh shards
cd "$(dirname "$0")/.."
MODE=${1:?ref|e50|ext_e50|ext_v61}
EXE=build/Release/SearchEval.exe
CONC=${R13_CONC:-2}
V61_TRACE=equity_data/exploiter_r11/r11_E25_ensemble_882.pt     # 85ee0851
E50_TRACE=equity_data/exploiter_r11/r11_E50_ensemble_882.pt     # 228c8f35
R=equity_data/exploiter_r13
UNITS=()
case "$MODE" in
  ref)     TRACE=$V61_TRACE; OUT=$R/gate_ref; UNITS+=("s0m00:720260806") ;;
  e50)     TRACE=$E50_TRACE; OUT=$R/gate_e50
           for s in 0 1 4 5 6 7 8 9 10 11; do for ((mi = 0; mi < 32; mi++)); do UNITS+=("s${s}m$(printf %02d $mi):$((720260806 + s * 1000000 + mi * 1000))"); done; done ;;
  ext_e50) TRACE=$E50_TRACE; OUT=$R/ext_e50
           for j in 0 1 2 3 4 5 6 7; do for ((mi = 0; mi < 32; mi++)); do UNITS+=("x${j}m$(printf %02d $mi):$((850000000 + j * 1000000 + mi * 1000))"); done; done ;;
  ext_v61) TRACE=$V61_TRACE; OUT=$R/ext_v61
           for j in 0 1 2 3 4 5 6 7; do for ((mi = 0; mi < 32; mi++)); do UNITS+=("x${j}m$(printf %02d $mi):$((850000000 + j * 1000000 + mi * 1000))"); done; done ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
mkdir -p "$OUT"; LOG=$OUT/driver.log
echo "R13_START $(date) mode=$MODE trace=$(md5sum "$TRACE" | cut -c1-8) exe=$(md5sum $EXE | cut -c1-8) search=$(md5sum hearts_ai_search_match.pt | cut -c1-8) equity=$(md5sum hearts_equity.pt | cut -c1-8) units=${#UNITS[@]} conc=$CONC" >> "$LOG"
lowpri() {
  [ "${HEARTS_NO_LOWPRI:-0}" = "1" ] && return
  powershell -NoProfile -Command "Get-Process SearchEval -ErrorAction SilentlyContinue | ForEach-Object { \$_.PriorityClass = 'BelowNormal' }" > /dev/null 2>&1
}
run_unit() {
  local name=$1 seed=$2 rc
  rm -f "$OUT/$name.csv" "$OUT/$name.tricks.csv" "$OUT/$name.done"
  "$EXE" --search-model hearts_ai_search_match.pt --equity-model hearts_equity.pt \
    --opponent-model "$TRACE" --shooter sel --pass-search --k 64 --matches 1 \
    --seed "$seed" --cuda --out "$OUT/$name.csv" --tricks-out "$OUT/$name.tricks.csv" \
    > "$OUT/$name.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -s "$OUT/$name.csv" ]; then echo "$seed $(date +%s)" > "$OUT/$name.done"; fi
  echo "unit $name DONE rc=$rc $(date +%T)" >> "$LOG"
  return $rc
}
fail=0; started=0
for entry in "${UNITS[@]}"; do
  name=${entry%%:*}; seed=${entry##*:}
  [ -f "$OUT/$name.done" ] && continue
  [ -f r9_STOP ] && { echo "R13_STOP file seen $(date)" >> "$LOG"; break; }
  while [ "$(jobs -rp | wc -l)" -ge "$CONC" ]; do wait -n || fail=1; done
  [ -f r9_STOP ] && { echo "STOP file seen after a unit ended $(date)" >> "$LOG"; break; }
  run_unit "$name" "$seed" &
  started=$((started + 1))
  sleep 2; lowpri
done
wait || fail=1
missing=0
for entry in "${UNITS[@]}"; do name=${entry%%:*}; [ -f "$OUT/$name.done" ] || missing=$((missing + 1)); done
echo "R13_END mode=$MODE started=$started missing=$missing $(date)" >> "$LOG"
if [ "$missing" = "0" ]; then echo "R13_DONE mode=$MODE $(date)" >> "$LOG"; exit 0; fi
echo "R13_INCOMPLETE mode=$MODE missing=$missing (re-run to resume) $(date)" >> "$LOG"; exit 1
