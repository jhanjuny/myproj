# 멤브레인 이어 하기 (2026-12-10). 12/10 03:00 Claude 앱 자동 업데이트로 WSL이 내려가 중단된 것을 재개.
# Windows 쪽 WMI로 띄운 wsl.exe가 이 스크립트를 끝까지 붙잡고 있어 WSL이 내려가지 않게 한다.
cd /mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o
L=~/dft_scratch/cr2o_logs; S=$L/SUB_STATUS; PY=~/miniforge3/envs/dft/bin/python
if pgrep -f "cr2o_substrates.py|cr2o_bands.py" > /dev/null; then echo "already running"; exit 1; fi
echo "membrane resume retry (part2 empty-start bug fixed)" >> $S
echo "membrane_resume start $(date)" >> $S
OMP_NUM_THREADS=1 $PY cr2o_substrates.py --job membrane < /dev/null > $L/sub_membrane_resume.log 2>&1
echo "membrane_resume end rc=$? $(date)" >> $S
echo DONE >> $S
