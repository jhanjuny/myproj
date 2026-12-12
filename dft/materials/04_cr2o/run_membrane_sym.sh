# 멤브레인 대칭화 검정 (2026-12-11): 15_membrane 비대칭이 물리인지 수치 표류인지.
# vc-relax(S4 대칭 시작) → 발행 → cr2o_bands.py 밴드 → 발행. 이완 스크래치는 finish()가, 밴드 스크래치는 job_bands()가 지운다.
cd /mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o
L=~/dft_scratch/cr2o_logs; S=$L/MEMSYM_STATUS; PY=~/miniforge3/envs/dft/bin/python
if pgrep -f "cr2o_substrates.py|cr2o_bands.py" > /dev/null; then echo "already running"; exit 1; fi
echo "membrane_sym start $(date)" > $S
OMP_NUM_THREADS=1 $PY cr2o_substrates.py --job membrane-sym < /dev/null > $L/memsym.log 2>&1
echo "membrane_sym end rc=$? $(date)" >> $S
echo DONE >> $S
