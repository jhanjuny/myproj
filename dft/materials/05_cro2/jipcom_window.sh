#!/usr/bin/env bash
# 집컴(DESKTOP-AK5OK8H) 전용 실행기. 10:00~22:00에만 계산하고, 22:00이 되면 저장하고 스스로 멈춘다.
#  (12/14 사용자 정정: 16시 정지 -> 22시 정지. 멈출 때 그냥 죽이지 않고 QE에 저장 후 정지를 요청한다.)
#  - 집컴의 Windows 예약 작업이 매일 10:00에 이 스크립트를 앞에서(foreground) 실행한다.
#    (집컴 WSL은 띄운 쪽 세션이 끝나면 백그라운드 작업이 같이 죽으므로 nohup 방식은 쓰지 않는다.)
#  - 할 일 목록: ~/dft_run/jobs.txt (한 줄에 작업 이름 하나, 예: s100_n1). 끝난 작업은 summary.json으로 건너뛴다.
#  - 저장하고 멈춘 이완은 다음 실행 때 멈춘 지점에서 이어진다(cro2_phase2.py restart).
#    전원이 그냥 꺼진 경우처럼 저장을 못 했으면 마지막으로 끝난 이온 단계 구조에서 이어진다(resume_geometry).
#  - 발행은 하지 않는다(CRO2_NO_PUBLISH=1). 결과는 lab-esc가 가져가서 발행한다.
RUN=~/dft_run
HERE=~/myproj/dft/materials/05_cro2
PY=~/miniforge3/envs/dft/bin/python
START_H=10
END_H=22
STOP_WAIT=300        # 저장 후 정지를 기다리는 최대 시간(초). 넘으면 강제로 끝낸다.
mkdir -p "$RUN"
log() { echo "$(date '+%F %T') $*" >> "$RUN/window.log"; }
in_window() { h=$(date +%-H); [ "$h" -ge "$START_H" ] && [ "$h" -lt "$END_H" ]; }
clear_exit() { rm -f "$HOME"/dft_scratch/p2_*/p2_*.EXIT; }
# 저장 후 정지: QE(pw.x)는 outdir에 <prefix>.EXIT 파일이 생기면 전하 밀도·파동함수·이완 이력을 저장하고 스스로 끝난다.
# 그러면 cro2_phase2.py도 다음 단계로 넘어가지 않고 끝난다. 정해진 시간 안에 안 끝나면 예전처럼 강제로 끝낸다.
stop_all() {
  if pgrep -x pw.x > /dev/null; then
    for d in "$HOME"/dft_scratch/p2_*; do [ -d "$d" ] && touch "$d/$(basename "$d").EXIT"; done
    t=0
    while { pgrep -x pw.x > /dev/null || kill -0 "$PID" 2>/dev/null; } && [ "$t" -lt "$STOP_WAIT" ]; do sleep 2; t=$((t + 2)); done
    if pgrep -x pw.x > /dev/null || kill -0 "$PID" 2>/dev/null; then log "저장 후 정지가 ${STOP_WAIT}초 안에 안 끝남 — 강제 종료"; else log "저장하고 멈춤 (${t}초)"; fi
  fi
  pkill -f cro2_phase2.py; sleep 2; pkill -x pw.x; pkill -x projwfc.x
  clear_exit
}

if ! in_window; then log "창 밖이라 시작 안 함"; exit 0; fi
exec 9> "$RUN/lock"
if ! flock -n 9; then log "이미 실행 중"; exit 0; fi
if [ ! -s "$RUN/jobs.txt" ]; then log "jobs.txt 없음"; exit 0; fi

export OMP_NUM_THREADS=1 CRO2_NPROCS="${CRO2_NPROCS:-4}" CRO2_NO_PUBLISH=1
ONLY=$(grep -v '^#' "$RUN/jobs.txt" | tr -d '\r' | awk 'NF' | paste -sd, -)
cd "$HERE" || exit 1
clear_exit           # 지난번에 남은 정지 요청 파일이 있으면 새 계산이 시작하자마자 멈춘다
log "시작 only=$ONLY nprocs=$CRO2_NPROCS"
nice -n 10 "$PY" cro2_phase2.py --only "$ONLY" >> "$RUN/p2.log" 2>&1 &
PID=$!
while kill -0 "$PID" 2>/dev/null; do
  if ! in_window; then log "${END_H}시 — 저장하고 정지"; stop_all; break; fi
  sleep 30
done
wait "$PID" 2>/dev/null
log "끝 rc=$?"
