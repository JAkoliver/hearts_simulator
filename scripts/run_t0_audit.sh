#!/bin/bash
# T0 information audit, Part A driver (docs/information_audit_t0_prereg.md §3, §8).
# UNIT = one SearchEval --threat-bank --bank-select all process over 8 natural
# self-play matches of the v6.1 diagnostic trace (no clone at the table);
# every eligible decision (play, >= 2 legal) is judged with probability
# 1/T0_SAMPLE (hash of seed and decision index), K = 256, two seeds (A, B).
# A unit is COMPLETE when its .done marker exists (rc 0 + non-empty .tbk); a
# killed unit is deleted and replayed from scratch (deterministic per seed).
# <= T0_CONC concurrent (default 2). Stop file: r9_STOP (house convention).
# Modes:
#   probe  : pace only - 2 units at throwaway seeds 898,000,000 + u*8,000,
#            T0_SAMPLE (default 8), <= 15 states each
#   audit  : units u000.. at 900,000,000 + u*8,000; T0_UNITS and T0_SAMPLE
#            are REQUIRED and are fixed by the freeze record
#   bash scripts/run_t0_audit.sh <mode>       (HEARTS_NO_LOWPRI=1 = full speed)
cd "$(dirname "$0")/.."
MODE=${1:?probe|audit}
EXE=build/Release/SearchEval.exe
CONC=${T0_CONC:-2}
DIAG=equity_data/threat_bank/v61_diag_882.pt
SEARCH=hearts_ai_search_match.pt
EQ=hearts_equity.pt
UNITS=()
case "$MODE" in
  probe) OUT=equity_data/t0_audit/probe; SAMPLE=${T0_SAMPLE:-8}; MAXS=15
         for ((u = 0; u < 2; u++)); do UNITS+=("p$u:$((898000000 + u * 8000))"); done ;;
  audit) OUT=equity_data/t0_audit/partA; SAMPLE=${T0_SAMPLE:?T0_SAMPLE from the freeze record}; MAXS=0
         N=${T0_UNITS:?T0_UNITS from the freeze record}
         for ((u = 0; u < N; u++)); do UNITS+=("u$(printf %03d $u):$((900000000 + u * 8000))"); done ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
COMMON=(--matches 8 --bank-select all --bank-seed-key decision --bank-sample "$SAMPLE"
        --bank-k 256 --bank-seeds 2 --bank-max-states "$MAXS")
mkdir -p "$OUT"; LOG=$OUT/driver.log
echo "T0A_START $(date) mode=$MODE exe=$(md5sum $EXE | cut -c1-8) diag=$(md5sum $DIAG | cut -c1-8) search=$(md5sum $SEARCH | cut -c1-8) equity=$(md5sum $EQ | cut -c1-8) units=${#UNITS[@]} conc=$CONC common=${COMMON[*]}" >> "$LOG"
lowpri() {
  [ "${HEARTS_NO_LOWPRI:-0}" = "1" ] && return
  powershell -NoProfile -Command "Get-Process SearchEval -ErrorAction SilentlyContinue | ForEach-Object { \$_.PriorityClass = 'BelowNormal' }" > /dev/null 2>&1
}
run_unit() {
  local name=$1 seed=$2 rc t0=$(date +%s)
  rm -f "$OUT/$name.tbk" "$OUT/$name.done"
  "$EXE" --search-model "$SEARCH" --equity-model "$EQ" --opponent-model "$DIAG" \
    --threat-bank --k 64 --seed "$seed" --cuda \
    "${COMMON[@]}" --bank-out "$OUT/$name.tbk" > "$OUT/$name.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -s "$OUT/$name.tbk" ]; then echo "$seed $(date +%s)" > "$OUT/$name.done"; fi
  echo "unit $name DONE rc=$rc wall=$(( $(date +%s) - t0 ))s $(date +%T)" >> "$LOG"
  return $rc
}
fail=0; started=0
for entry in "${UNITS[@]}"; do
  name=${entry%%:*}; seed=${entry##*:}
  [ -f "$OUT/$name.done" ] && continue
  [ -f r9_STOP ] && { echo "T0A_STOP file seen $(date)" >> "$LOG"; break; }
  while [ "$(jobs -rp | wc -l)" -ge "$CONC" ]; do wait -n || fail=1; done
  [ -f r9_STOP ] && { echo "STOP file seen after a unit ended; not starting more $(date)" >> "$LOG"; break; }
  run_unit "$name" "$seed" &
  started=$((started + 1))
  sleep 2; lowpri
done
wait || fail=1
missing=0
for entry in "${UNITS[@]}"; do name=${entry%%:*}; [ -f "$OUT/$name.done" ] || missing=$((missing + 1)); done
echo "T0A_END mode=$MODE started=$started missing=$missing $(date)" >> "$LOG"
if [ "$missing" = "0" ]; then echo "T0A_DONE mode=$MODE $(date)" >> "$LOG"; exit 0; fi
echo "T0A_INCOMPLETE mode=$MODE missing=$missing (re-run to resume) $(date)" >> "$LOG"; exit 1
