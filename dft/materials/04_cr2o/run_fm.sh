#!/usr/bin/env bash
# run_all.sh가 끝나면(ALL_DONE) T1, T2의 FM 단일점 계산을 6코어씩 병렬로 돌린다.
set -u
PY=~/miniforge3/envs/dft/bin/python
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o
LOG=~/dft_scratch/cr2o_logs
cd "$HERE"
while [ ! -f "$LOG/ALL_DONE" ]; do sleep 60; done
$PY run_cr2o.py --job slab --reg T1 --mag fm --nprocs 6 > "$LOG/08_T1_fm.log" 2>&1 &
$PY run_cr2o.py --job slab --reg T2 --mag fm --nprocs 6 > "$LOG/08_T2_fm.log" 2>&1 &
wait
echo "FM DONE $(date)" > "$LOG/FM_DONE"
