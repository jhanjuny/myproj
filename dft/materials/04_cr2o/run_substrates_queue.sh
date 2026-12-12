# Cr2O 기판 비교 → STO 덮기 → 멤브레인 (2026-12-09). 상태: ~/dft_scratch/cr2o_logs/SUB_STATUS
cd /mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o
L=~/dft_scratch/cr2o_logs; S=$L/SUB_STATUS; PY=~/miniforge3/envs/dft/bin/python
if pgrep -f "cr2o_substrates.py|cr2o_bands.py" > /dev/null; then echo "already running"; exit 1; fi
echo "queue start $(date)" > $S
step() { echo "$1 start $(date)" >> $S; OMP_NUM_THREADS=1 $PY cr2o_substrates.py "${@:2}" < /dev/null > $L/sub_$1.log 2>&1; echo "$1 end rc=$? $(date)" >> $S; }
for s in LAO LSAT DSO KTO MgO100 MgO111; do step strain_$s --job strain --sub $s; done
step summary --job summary
step capped --job capped
step membrane --job membrane
echo DONE >> $S
