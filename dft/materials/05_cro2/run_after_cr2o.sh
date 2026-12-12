#!/usr/bin/env bash
# 2026-12-08: 04_cr2o 슬랩 재개 계산(run_resume.sh)이 끝나면 CrO2 벌크 전자구조를 돌린다.
#  - 끝남 판정: RESUME_DONE 파일이 생기거나, run_resume.sh / run_cr2o.py 프로세스가
#    5분 간격 두 번 연속 하나도 없을 때 (Cr2O 쪽이 비정상 종료해도 기다리다 멈추지 않게).
#  - U=0 (기본, 문헌상 GGA로 충분) -> U=3 (비교) 순서. 앞이 실패해도 뒤는 돈다.
set -u
PY=~/miniforge3/envs/dft/bin/python
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/05_cro2
LOG=~/dft_scratch/cro2_logs
DONE=~/dft_scratch/cr2o_logs/RESUME_DONE
mkdir -p "$LOG"
echo "waiting for cr2o since $(date)" > "$LOG/STATUS"

idle=0
while [ ! -f "$DONE" ]; do
  if pgrep -f "run_resume.sh|run_cr2o.py" > /dev/null; then idle=0; else idle=$((idle+1)); fi
  [ "$idle" -ge 2 ] && break
  sleep 300
done

cd "$HERE"
for U in 0 3; do
  echo "U=$U start $(date)" >> "$LOG/STATUS"
  $PY cro2_electronic.py --u $U --nprocs 6 < /dev/null > "$LOG/u${U}.log" 2>&1
  echo "U=$U end rc=$? $(date)" >> "$LOG/STATUS"
done
echo "CRO2 DONE $(date)" > "$LOG/CRO2_DONE"
