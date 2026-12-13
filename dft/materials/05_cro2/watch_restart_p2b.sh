#!/usr/bin/env bash
# 12/13: 지금 도는 대기열(옛 코드)은 s001_n2 이완이 끝나면 원자 밀도에서 최종 scf를 새로 시작한다(다른 자기 상태로 갈 수 있음).
# 이완이 끝나 scf가 막 시작된 순간 내 프로세스만 멈추고, 새 코드(이완 밀도 이어받기·자화 점검)로 대기열을 다시 띄운다.
LOG=~/dft_scratch/cro2_logs
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/05_cro2
until [ -f "$HERE/phase2/s001_n2/scf/espresso.pwo" ] || ! pgrep -f cro2_phase2.py > /dev/null; do sleep 15; done
if pgrep -f cro2_phase2.py > /dev/null; then
  pkill -f run_phase2.sh; pkill -f cro2_phase2.py; sleep 3
  for p in $(pgrep -f "pw.x"); do case "$(readlink /proc/$p/cwd)" in *05_cro2/phase2*) kill $p;; esac; done
  sleep 5
  rm -f "$HERE/phase2/s001_n2/scf/espresso.pwo"   # 막 시작한 scf 흔적 제거 -> 새 코드가 이완을 건너뛰고 밀도를 이어받는다
fi
echo "restart with rho-continue $(date)" >> "$LOG/P2_STATUS"
cd "$HERE" && nohup setsid bash run_phase2.sh > /dev/null 2>&1 < /dev/null &
