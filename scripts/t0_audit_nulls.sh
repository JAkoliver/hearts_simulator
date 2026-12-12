#!/bin/bash
# T0 information audit - null contracts 1-3 (docs/information_audit_t0_prereg.md §3.2).
#   1: `gated` mode on the new binary reproduces round-12' bank unit u000
#      (seed 800,000,000, clone in odd matches, K 256, 1 seed) bitwise.
#   2: one match (seed 897,000,000, no clone), K 16 x 2 seeds, decision-keyed
#      seeds: every `gated` record equals its `all`-mode record (selection
#      does not change judging). K is immaterial to the property; 16 keeps
#      the all-mode run of a whole match short.
#   3: act_champ / gate bits of 200 states of contract 2's all-mode file
#      equal the Python 8a89da90 argmax / v6.1 ensemble gates.
# Contracts 1 and 2 run concurrently (2 SearchEval = the house cap).
#   bash scripts/t0_audit_nulls.sh        (HEARTS_NO_LOWPRI=1 = full speed)
cd "$(dirname "$0")/.."
EXE=build/Release/SearchEval.exe
DIAG=equity_data/threat_bank/v61_diag_882.pt
OUT=equity_data/t0_audit/nulls
mkdir -p "$OUT"; LOG=$OUT/nulls.log
J=(--search-model hearts_ai_search_match.pt --equity-model hearts_equity.pt --opponent-model "$DIAG" --threat-bank --k 64 --cuda)
echo "T0NULL_START $(date) exe=$(md5sum $EXE | cut -c1-8) diag=$(md5sum $DIAG | cut -c1-8) search=$(md5sum hearts_ai_search_match.pt | cut -c1-8) equity=$(md5sum hearts_equity.pt | cut -c1-8) clone=$(md5sum shooter_sel_v2.pt | cut -c1-8)" >> "$LOG"
lowpri() {
  [ "${HEARTS_NO_LOWPRI:-0}" = "1" ] && return
  powershell -NoProfile -Command "Get-Process SearchEval -ErrorAction SilentlyContinue | ForEach-Object { \$_.PriorityClass = 'BelowNormal' }" > /dev/null 2>&1
}
c1() {
  "$EXE" "${J[@]}" --attacker-model shooter_sel_v2.pt --seed 800000000 --matches 8 \
    --bank-k 256 --bank-seeds 1 --bank-sample 1 --bank-max-states 0 \
    --bank-out "$OUT/c1_u000.tbk" > "$OUT/c1.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && cmp -s "$OUT/c1_u000.tbk" equity_data/threat_bank/bank_K256/u000.tbk; then
    echo "NULL 1 PASS (u000 bitwise, $(stat -c %s "$OUT/c1_u000.tbk") B) $(date +%T)" >> "$LOG"
  else
    echo "NULL 1 FAIL rc=$rc $(date +%T)" >> "$LOG"
  fi
}
c2() {
  local C=(--seed 897000000 --matches 1 --bank-k 16 --bank-seeds 2 --bank-sample 1 --bank-max-states 0 --bank-seed-key decision)
  "$EXE" "${J[@]}" "${C[@]}" --bank-select gated --bank-out "$OUT/c2_gated.tbk" > "$OUT/c2_gated.log" 2>&1 || echo "c2 gated rc=$?" >> "$LOG"
  "$EXE" "${J[@]}" "${C[@]}" --bank-select all --bank-out "$OUT/c2_all.tbk" > "$OUT/c2_all.log" 2>&1 || echo "c2 all rc=$?" >> "$LOG"
  python -u threat_bank.py audit_c2 "$OUT/c2_gated.tbk" "$OUT/c2_all.tbk" >> "$LOG" 2>&1
  python -u threat_bank.py audit_c3 "$OUT/c2_all.tbk" >> "$LOG" 2>&1
}
c1 &
sleep 2; lowpri
c2 &
sleep 5; lowpri
wait
echo "T0NULL_END $(date)" >> "$LOG"
