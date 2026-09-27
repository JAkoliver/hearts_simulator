#!/bin/bash
# Round-12 passing audit driver (docs/passing_audit_r12_prereg.md §2/§4).
# UNIT = one 250-deal chunk per SearchEval process (single-threaded CPU
# raw play + GPU search pass); chunk c of block B has env seed
# 781,000,000 + c*1000; a chunk is COMPLETE when its .done marker exists
# (rc 0 + non-empty CSV); a killed chunk is deleted and replayed from
# scratch (deterministic). <= R12_CONC concurrent (default 8: CPU-bound,
# torch pinned to one thread per process). r9_STOP stops launching.
# Modes:
#   probe            : block A, 100 deals, seed 780,000,000 (rows discarded)
#   B                : block B, 40 chunks x 250 (seed 781M + c*1000)
#   C                : block C, chunks 0-3 of block B re-run with --pass-seed-offset 500
#   D                : block D, block B's chunks with --anchor-model (v3-m7)
#   ext              : registered extension, 40 chunks (seed 782M + c*1000)
#   bash scripts/run_r12_audit.sh <mode>     (HEARTS_NO_LOWPRI=1 for full speed)
cd "$(dirname "$0")/.."
MODE=${1:?probe|B|C|D|ext}
EXE=build/Release/SearchEval.exe
CONC=${R12_CONC:-8}
OPP=equity_data/exploiter_r11/r11_E25_ensemble_882.pt        # 85ee0851 (v6.1)
SEARCH=hearts_ai_search_match.pt                             # 3a2abd36
ANCHOR=legacy_v3_pass238/hearts_ai_grandmaster_v3_milestone7.pt
CAND=24; PK=24; N=250
UNITS=(); EXTRA=()
case "$MODE" in
  probe) OUT=equity_data/passing_r12/probe; UNITS+=("c000:780000000"); N=100 ;;
  B)     OUT=equity_data/passing_r12/B; for ((c = 0; c < 40; c++)); do UNITS+=("c$(printf %03d $c):$((781000000 + c * 1000))"); done ;;
  C)     OUT=equity_data/passing_r12/C; EXTRA=(--pass-seed-offset 500); for ((c = 0; c < 4; c++)); do UNITS+=("c$(printf %03d $c):$((781000000 + c * 1000))"); done ;;
  D)     OUT=equity_data/passing_r12/D; EXTRA=(--anchor-model "$ANCHOR"); for ((c = 0; c < 40; c++)); do UNITS+=("c$(printf %03d $c):$((781000000 + c * 1000))"); done ;;
  ext)   OUT=equity_data/passing_r12/ext; for ((c = 0; c < 40; c++)); do UNITS+=("c$(printf %03d $c):$((782000000 + c * 1000))"); done ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
mkdir -p "$OUT"; LOG=$OUT/driver.log
echo "R12_START $(date) mode=$MODE exe=$(md5sum $EXE | cut -c1-8) opp=$(md5sum $OPP | cut -c1-8) search=$(md5sum $SEARCH | cut -c1-8) units=${#UNITS[@]} conc=$CONC cand=$CAND pk=$PK n=$N extra=${EXTRA[*]}" >> "$LOG"
lowpri() {
  [ "${HEARTS_NO_LOWPRI:-0}" = "1" ] && return
  powershell -NoProfile -Command "Get-Process SearchEval -ErrorAction SilentlyContinue | ForEach-Object { \$_.PriorityClass = 'BelowNormal' }" > /dev/null 2>&1
}
run_unit() {
  local name=$1 seed=$2 rc
  rm -f "$OUT/$name.csv" "$OUT/$name.done"
  "$EXE" --search-model "$SEARCH" --opponent-model "$OPP" --pass-audit \
    --pass-candidates $CAND --pass-k $PK --deals $N --seed "$seed" --cuda \
    "${EXTRA[@]}" --out "$OUT/$name.csv" > "$OUT/$name.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -s "$OUT/$name.csv" ]; then echo "$seed $(date +%s)" > "$OUT/$name.done"; fi
  echo "unit $name DONE rc=$rc $(date +%T)" >> "$LOG"
  return $rc
}
fail=0; started=0
for entry in "${UNITS[@]}"; do
  name=${entry%%:*}; seed=${entry##*:}
  [ -f "$OUT/$name.done" ] && continue
  [ -f r9_STOP ] && { echo "R12_STOP file seen; not starting more units $(date)" >> "$LOG"; break; }
  while [ "$(jobs -rp | wc -l)" -ge "$CONC" ]; do wait -n || fail=1; done
  [ -f r9_STOP ] && { echo "STOP file seen after a unit ended; not starting more $(date)" >> "$LOG"; break; }
  run_unit "$name" "$seed" &
  started=$((started + 1))
  sleep 1; lowpri
done
wait || fail=1
missing=0
for entry in "${UNITS[@]}"; do name=${entry%%:*}; [ -f "$OUT/$name.done" ] || missing=$((missing + 1)); done
echo "R12_END mode=$MODE started=$started missing=$missing $(date)" >> "$LOG"
if [ "$missing" = "0" ]; then echo "R12_DONE mode=$MODE $(date)" >> "$LOG"; exit 0; fi
echo "R12_INCOMPLETE mode=$MODE missing=$missing (re-run to resume) $(date)" >> "$LOG"; exit 1
