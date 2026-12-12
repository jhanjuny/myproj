cd /mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o
L=~/dft_scratch/cr2o_logs
echo "05_sto_T1_afm start (beta0.1) $(date)" >> $L/BANDS_STATUS
OMP_NUM_THREADS=1 ~/miniforge3/envs/dft/bin/python cr2o_bands.py --try 05_sto_T1_afm --nprocs 6 < /dev/null > $L/bands_05_sto_T1_afm.log 2>&1
echo "05_sto_T1_afm end rc=$? $(date)" >> $L/BANDS_STATUS
echo DONE >> $L/BANDS_STATUS
