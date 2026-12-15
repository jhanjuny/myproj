#!/usr/bin/env bash
# CrO2 4단계 기준 계산(Cr, Cr2O3, O2, O3)을 슬랩 대기열 앞에 끼워 넣는다 (2026-12-15 사용자 결정).
# 1) 도는 슬랩 pw.x에 EXIT 파일로 "저장하고 멈춤"을 요청하고 그 대기열이 끝나길 기다린다.
# 2) cro2_phase4_refs.py (끝난 작업은 summary.json으로 건너뜀) -> 분석·발행.
# 3) 슬랩 대기열(run_phase2.sh)을 다시 띄운다. 멈춘 슬랩은 restart로 잇는다.
# 띄우기: nohup setsid bash run_phase4.sh > /dev/null 2>&1 < /dev/null &
set -u
PY=~/miniforge3/envs/dft/bin/python
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/05_cro2
LOG=~/dft_scratch/cro2_logs
cd "$HERE"
if pgrep -f "cro2_phase2.py" > /dev/null; then
  for d in ~/dft_scratch/p2_*; do touch "$d/$(basename "$d").EXIT"; done
  echo "phase2 EXIT 요청 $(date)" >> "$LOG/P2_STATUS"
  while pgrep -f "run_phase2.sh|cro2_phase2.py" > /dev/null; do sleep 10; done
  rm -f ~/dft_scratch/p2_*/*.EXIT
fi
echo "phase4 refs start $(date)" >> "$LOG/P2_STATUS"
$PY cro2_phase4_refs.py < /dev/null >> "$LOG/p4.log" 2>&1
echo "phase4 refs end rc=$? $(date)" >> "$LOG/P2_STATUS"
nohup setsid bash run_phase2.sh > /dev/null 2>&1 < /dev/null &
