cd /mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o
L=~/dft_scratch/cr2o_logs; echo "waiting $(date)" > $L/BANDS_STATUS

for T in 01_free_afm_vcrelax 03_free_afm_a3905 05_sto_T1_afm; do
  echo "$T start $(date)" >> $L/BANDS_STATUS
  OMP_NUM_THREADS=1 ~/miniforge3/envs/dft/bin/python cr2o_bands.py --try $T --nprocs 6 < /dev/null > $L/bands_$T.log 2>&1
  echo "$T end rc=$? $(date)" >> $L/BANDS_STATUS
done
echo DONE >> $L/BANDS_STATUS
