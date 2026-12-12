#!/usr/bin/env bash
# Cr2O 계산 묶음 실행기 — 6코어 x 2 레인 병렬 (12코어 PC).
# 레인 A: STO 위 T1 AFM -> T3 AFM
# 레인 B: 자유 단층 3종(빠름) -> 맨 STO 슬랩 -> STO 위 T2 AFM
set -u
PY=~/miniforge3/envs/dft/bin/python
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o
LOG=~/dft_scratch/cr2o_logs
mkdir -p "$LOG"
cd "$HERE"

laneA() {
  $PY run_cr2o.py --job slab --reg T1 --mag afm --nprocs 6 > "$LOG/05_T1_afm.log" 2>&1
  $PY run_cr2o.py --job slab --reg T3 --mag afm --nprocs 6 > "$LOG/07_T3_afm.log" 2>&1
}
laneB() {
  $PY run_cr2o.py --job free_vc  --nprocs 6 > "$LOG/01_free_vc.log" 2>&1
  $PY run_cr2o.py --job free_fm  --nprocs 6 > "$LOG/02_free_fm.log" 2>&1
  $PY run_cr2o.py --job free_sto --nprocs 6 > "$LOG/03_free_sto.log" 2>&1
  $PY run_cr2o.py --job bare     --nprocs 6 > "$LOG/04_bare.log" 2>&1
  $PY run_cr2o.py --job slab --reg T2 --mag afm --nprocs 6 > "$LOG/06_T2_afm.log" 2>&1
}
laneA &
laneB &
wait
echo "ALL DONE $(date)" > "$LOG/ALL_DONE"
