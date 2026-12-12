#!/usr/bin/env bash
# 2026-12-08: 11/19 21:06에 중단된 슬랩 계산 재개.
#  - T1, T2 AFM: 중단 직전 구조에서 이어서 이완 (run_cr2o.py가 espresso_partN.pwo로 보존 후 재시작)
#  - T3 AFM: T1 이완 구조에서 Cr2O만 (1/2, 0)a 옮겨 새로 시작
#  - 각 AFM이 끝나면 같은 레인에서 FM 단일점
# 물리 코어 6개(SMT 12) → 레인 3개 x 4 rank. results.json이 있으면 건너뛴다(다시 실행해도 안전).
set -u
PY=~/miniforge3/envs/dft/bin/python
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o
LOG=~/dft_scratch/cr2o_logs
mkdir -p "$LOG"
cd "$HERE"

done_() { [ -f "outputs/$1/results.json" ]; }

lane() {  # lane <reg> <afm_try> <fm_try> [extra args for afm]
  local reg=$1 afm=$2 fm=$3; shift 3
  if ! done_ "$afm"; then
    $PY run_cr2o.py --job slab --reg "$reg" --mag afm --nprocs 4 "$@" > "$LOG/${afm}_resume.log" 2>&1
  fi
  if done_ "$afm" && ! done_ "$fm"; then
    $PY run_cr2o.py --job slab --reg "$reg" --mag fm --nprocs 4 > "$LOG/${fm}.log" 2>&1
  fi
  echo "$reg lane end $(date)" >> "$LOG/RESUME_PROGRESS"
}

lane T1 05_sto_T1_afm 08_sto_T1_fm &
lane T2 06_sto_T2_afm 08_sto_T2_fm &
( sleep 60; lane T3 07_sto_T3_afm 08_sto_T3_fm --init-from T1 ) &
wait
echo "RESUME DONE $(date)" > "$LOG/RESUME_DONE"
