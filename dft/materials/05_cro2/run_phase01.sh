#!/usr/bin/env bash
# CrO2 0·1단계 대기열 (2026-12-11). 끝난 작업은 summary.json으로 건너뛴다 -> 끊기면 이 파일만 다시 띄우면 된다.
# 띄우기: nohup setsid bash run_phase01.sh > /dev/null 2>&1 < /dev/null &
set -u
PY=~/miniforge3/envs/dft/bin/python
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/05_cro2
LOG=~/dft_scratch/cro2_logs
mkdir -p "$LOG"
cd "$HERE"
echo "phase01 start $(date)" >> "$LOG/P01_STATUS"
# 다른 세션(예: Cr2O) pw.x가 돌고 있으면 끝날 때까지 기다린다(코어 겹침 방지). 아직 우리 python은 안 떴으니 보이는 pw.x는 전부 남의 것
while pgrep -f "pw.x" > /dev/null; do
  echo "waiting other pw.x $(date)" >> "$LOG/P01_STATUS"; sleep 300
done
$PY cro2_phase01.py < /dev/null >> "$LOG/p01.log" 2>&1
rc=$?
echo "phase01 end rc=$rc $(date)" >> "$LOG/P01_STATUS"
[ $rc -eq 0 ] && echo "DONE $(date)" > "$LOG/P01_DONE"
