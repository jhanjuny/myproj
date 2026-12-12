#!/usr/bin/env bash
# 12/12: s001_n1이 끝나면(옛 설정 그대로 마무리) 대기열을 새 설정(이완 성긴 k)으로 다시 띄운다.
LOG=~/dft_scratch/cro2_logs
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/05_cro2
until grep -q "\[done\] s001_n1" "$LOG/p2.log" || ! pgrep -f cro2_phase2.py > /dev/null; do sleep 20; done
if pgrep -f cro2_phase2.py > /dev/null; then
  pkill -f run_phase2.sh; pkill -f cro2_phase2.py; sleep 3
  for p in $(pgrep -f "pw.x"); do case "$(readlink /proc/$p/cwd)" in *05_cro2/phase2*) kill $p;; esac; done
  sleep 5
  rm -rf "$HERE"/phase2/s100_n1   # 막 시작한 다음 작업은 새 설정으로 처음부터
fi
echo "restart with relax-k $(date)" >> "$LOG/P2_STATUS"
cd "$HERE" && nohup setsid bash run_phase2.sh > /dev/null 2>&1 < /dev/null &
