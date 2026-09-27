#!/bin/bash
# Round-12' threat-bank driver (docs/threat_bank_r12b_prereg.md §3-4).
# UNIT = one SearchEval --threat-bank process over a block of matches; a unit
# is COMPLETE when its .done marker exists (rc 0 + non-empty .tbk); a killed
# unit is deleted and replayed from scratch (deterministic per seed).
# <= R12B_CONC concurrent (default 2: each unit holds a GPU searcher).
# Modes:
#   probe          : 20 states, throwaway seed 798,000,000 (pace only)
#   stage0         : 15 units x 8 matches (seed 799,000,000 + u*8000), sample 1-in-8,
#                    <= 34 states per unit, K 64,256,1024 x 2 seeds  (~500 states)
#   bank <K>       : stage 1, units of 8 matches (seed 800,000,000 + u*8000), K, 1 seed,
#                    every gated state; R12B_UNITS units (default 60)
#   bash scripts/run_r12b_bank.sh <mode> [K]     (HEARTS_NO_LOWPRI=1 = full speed)
cd "$(dirname "$0")/.."
MODE=${1:?probe|stage0|bank}
EXE=build/Release/SearchEval.exe
CONC=${R12B_CONC:-2}
DIAG=equity_data/threat_bank/v61_diag_882.pt
CLONE=shooter_sel_v2.pt
SEARCH=hearts_ai_search_match.pt
EQ=hearts_equity.pt
UNITS=(); COMMON=()
case "$MODE" in
  probe)  OUT=equity_data/threat_bank/probe; UNITS+=("u00:798000000")
          COMMON=(--matches 8 --bank-k 64,256,1024 --bank-seeds 2 --bank-sample 8 --bank-max-states 20) ;;
  stage0) OUT=equity_data/threat_bank/stage0
          for ((u = 0; u < 15; u++)); do UNITS+=("u$(printf %02d $u):$((799000000 + u * 8000))"); done
          COMMON=(--matches 8 --bank-k 64,256,1024 --bank-seeds 2 --bank-sample 8 --bank-max-states 34) ;;
  bank)   K=${2:?K}; OUT=equity_data/threat_bank/bank_K$K; N=${R12B_UNITS:-60}
          for ((u = 0; u < N; u++)); do UNITS+=("u$(printf %03d $u):$((800000000 + u * 8000))"); done
          COMMON=(--matches 8 --bank-k "$K" --bank-seeds 1 --bank-sample 1 --bank-max-states 0) ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
mkdir -p "$OUT"; LOG=$OUT/driver.log
echo "R12B_START $(date) mode=$MODE exe=$(md5sum $EXE | cut -c1-8) diag=$(md5sum $DIAG | cut -c1-8) clone=$(md5sum $CLONE | cut -c1-8) search=$(md5sum $SEARCH | cut -c1-8) equity=$(md5sum $EQ | cut -c1-8) units=${#UNITS[@]} conc=$CONC common=${COMMON[*]}" >> "$LOG"
lowpri() {
  [ "${HEARTS_NO_LOWPRI:-0}" = "1" ] && return
  powershell -NoProfile -Command "Get-Process SearchEval -ErrorAction SilentlyContinue | ForEach-Object { \$_.PriorityClass = 'BelowNormal' }" > /dev/null 2>&1
}
run_unit() {
  local name=$1 seed=$2 rc
  rm -f "$OUT/$name.tbk" "$OUT/$name.done"
  "$EXE" --search-model "$SEARCH" --equity-model "$EQ" --opponent-model "$DIAG" \
    --attacker-model "$CLONE" --threat-bank --k 64 --seed "$seed" --cuda \
    "${COMMON[@]}" --bank-out "$OUT/$name.tbk" > "$OUT/$name.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -s "$OUT/$name.tbk" ]; then echo "$seed $(date +%s)" > "$OUT/$name.done"; fi
  echo "unit $name DONE rc=$rc $(date +%T)" >> "$LOG"
  return $rc
}
fail=0; started=0
for entry in "${UNITS[@]}"; do
  name=${entry%%:*}; seed=${entry##*:}
  [ -f "$OUT/$name.done" ] && continue
  [ -f r9_STOP ] && { echo "R12B_STOP file seen $(date)" >> "$LOG"; break; }
  while [ "$(jobs -rp | wc -l)" -ge "$CONC" ]; do wait -n || fail=1; done
  [ -f r9_STOP ] && { echo "STOP file seen after a unit ended; not starting more $(date)" >> "$LOG"; break; }
  run_unit "$name" "$seed" &
  started=$((started + 1))
  sleep 2; lowpri
done
wait || fail=1
missing=0
for entry in "${UNITS[@]}"; do name=${entry%%:*}; [ -f "$OUT/$name.done" ] || missing=$((missing + 1)); done
echo "R12B_END mode=$MODE started=$started missing=$missing $(date)" >> "$LOG"
if [ "$missing" = "0" ]; then echo "R12B_DONE mode=$MODE $(date)" >> "$LOG"; exit 0; fi
echo "R12B_INCOMPLETE mode=$MODE missing=$missing (re-run to resume) $(date)" >> "$LOG"; exit 1
