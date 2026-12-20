#!/usr/bin/env bash
# 이 PC(lab-esc) 계산 시간대: 0시~8시에만 슬랩 대기열을 돌린다 (2026-12-16 사용자 결정 — 낮 사용과 겹쳐 렉).
# Windows 예약 작업 DFT_local_start(0:00)·DFT_local_stop(8:00)이 이 파일을 부른다.
#   bash local_window.sh start  : 0~8시 사이일 때만, 안 돌고 있으면 run_phase2.sh를 포그라운드로 돌린다(8시 stop까지 안 끝남)
#   bash local_window.sh stop   : EXIT 파일로 "저장하고 멈춤" 요청 -> 끝날 때까지 대기(최대 45분, 넘으면 강제 종료)
# 멈춘 relax는 다음 start 때 restart로 잇는다.
set -u
HERE=/mnt/d/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/05_cro2
LOG=~/dft_scratch/cro2_logs
mkdir -p "$LOG"
cd "$HERE"
mine='run_phase2.sh|cro2_phase2.py'

case "${1:-}" in
  start)
    h=$((10#$(date +%H)))
    if [ "$h" -ge 8 ]; then echo "window start 건너뜀(시간대 밖 ${h}시) $(date)" >> "$LOG/P2_STATUS"; exit 0; fi
    if pgrep -f "$mine" > /dev/null; then echo "window start: 이미 도는 중 $(date)" >> "$LOG/P2_STATUS"; exit 0; fi
    rm -f ~/dft_scratch/p[0-9]*_*/*.EXIT
    echo "window start $(date)" >> "$LOG/P2_STATUS"
    # 포그라운드로 돌린다: 예약 작업의 wsl.exe가 끝나면 WSL이 백그라운드 프로세스를 바로 죽인다
    # (12/17 0시 첫 실행이 그렇게 즉사 — 시험으로 확인). 8시 stop이 EXIT로 끝내면 이 wsl.exe도 끝난다.
    exec bash run_phase2.sh < /dev/null > /dev/null 2>&1
    ;;
  stop)
    if ! pgrep -f "$mine" > /dev/null; then echo "window stop: 도는 것 없음 $(date)" >> "$LOG/P2_STATUS"; exit 0; fi
    for d in ~/dft_scratch/p[0-9]*_*; do [ -d "$d" ] && touch "$d/$(basename "$d").EXIT"; done   # p01_(벌크 밴드)·p2_(슬랩)
    echo "window stop: EXIT 요청 $(date)" >> "$LOG/P2_STATUS"
    for i in $(seq 1 270); do pgrep -f "$mine" > /dev/null || break; sleep 10; done
    if pgrep -f "$mine" > /dev/null; then
      # 내 대기열의 프로세스 트리만 죽인다 (다른 세션 pw.x는 건드리지 않음)
      killtree() { local c; for c in $(pgrep -P "$1"); do killtree "$c"; done; kill "$1" 2>/dev/null; }
      for p in $(pgrep -f "$mine"); do killtree "$p"; done
      echo "window stop: 45분 안에 안 멈춰 강제 종료 $(date)" >> "$LOG/P2_STATUS"
    fi
    rm -f ~/dft_scratch/p[0-9]*_*/*.EXIT
    echo "window stop 완료 $(date)" >> "$LOG/P2_STATUS"
    ;;
  *) echo "usage: $0 start|stop"; exit 2 ;;
esac
