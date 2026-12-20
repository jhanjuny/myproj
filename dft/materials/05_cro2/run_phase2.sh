#!/usr/bin/env bash
# CrO2 2단계(두께별 슬랩) 대기열 (2026-12-11).
# 0·1단계 대기열(run_phase01.sh)이 끝나고 strain_001_f100·strain_100_f100 결과가 있어야 시작한다.
# 끝난 작업은 summary.json으로 건너뛰고, 끊긴 relax는 마지막 구조에서 잇는다 -> 끊기면 이 파일만 다시 띄우면 된다.
# 띄우기: nohup setsid bash run_phase2.sh > /dev/null 2>&1 < /dev/null &
set -u
export CRO2_SKIP=s100_n1,s100_n2   # 12/12: 집컴에 넘긴 작업
PY=~/miniforge3/envs/dft/bin/python
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/05_cro2
LOG=~/dft_scratch/cro2_logs
mkdir -p "$LOG"
cd "$HERE"
echo "phase2 queued $(date)" >> "$LOG/P2_STATUS"
while pgrep -f "run_phase01.sh|cro2_phase01.py" > /dev/null; do sleep 300; done
if [ ! -f phase01/strain_001_f100/summary.json ] || [ ! -f phase01/strain_100_f100/summary.json ]; then
  echo "phase01 결과 없음 -> 중단 $(date)" >> "$LOG/P2_STATUS"; exit 1
fi
# 다른 세션 pw.x가 돌고 있으면 기다린다
while pgrep -f "pw.x" > /dev/null; do echo "waiting other pw.x $(date)" >> "$LOG/P2_STATUS"; sleep 300; done
# 12/20: 이미 발행된 결과(벌크 이완·변형 벌크·슬랩 n1·n2)에 밴드를 채워 넣는다. 끝난 항목은 건너뛴다.
$PY cro2_bands.py --backfill < /dev/null >> "$LOG/bands.log" 2>&1
rc=$?
echo "bands backfill rc=$rc $(date)" >> "$LOG/P2_STATUS"
[ $rc -eq 75 ] && exit 75      # 정지 요청으로 멈춤 -> 슬랩으로 넘어가지 않는다
echo "phase2 start $(date)" >> "$LOG/P2_STATUS"
$PY cro2_phase2.py < /dev/null >> "$LOG/p2.log" 2>&1
rc=$?
echo "phase2 end rc=$rc $(date)" >> "$LOG/P2_STATUS"
[ $rc -eq 0 ] && echo "DONE $(date)" > "$LOG/P2_DONE"
