#!/usr/bin/env bash
# 집컴(DESKTOP-AK5OK8H) 전용 실행기. 10:00~16:00에만 계산하고, 16:00이 되면 스스로 멈춘다.
#  - 집컴의 Windows 예약 작업이 매일 10:00에 이 스크립트를 앞에서(foreground) 실행한다.
#    (집컴 WSL은 띄운 쪽 세션이 끝나면 백그라운드 작업이 같이 죽으므로 nohup 방식은 쓰지 않는다.)
#  - 할 일 목록: ~/dft_run/jobs.txt (한 줄에 작업 이름 하나, 예: s100_n1). 끝난 작업은 summary.json으로 건너뛴다.
#  - 끊긴 이완은 다음 날 마지막 구조에서 이어진다(cro2_phase2.py resume_geometry).
#  - 발행은 하지 않는다(CRO2_NO_PUBLISH=1). 결과는 lab-esc가 가져가서 발행한다.
RUN=~/dft_run
HERE=~/myproj/dft/materials/05_cro2
PY=~/miniforge3/envs/dft/bin/python
START_H=10
END_H=16
mkdir -p "$RUN"
log() { echo "$(date '+%F %T') $*" >> "$RUN/window.log"; }
in_window() { h=$(date +%-H); [ "$h" -ge "$START_H" ] && [ "$h" -lt "$END_H" ]; }
stop_all() { pkill -f cro2_phase2.py; sleep 2; pkill -x pw.x; pkill -x projwfc.x; }

if ! in_window; then log "창 밖이라 시작 안 함"; exit 0; fi
exec 9> "$RUN/lock"
if ! flock -n 9; then log "이미 실행 중"; exit 0; fi
if [ ! -s "$RUN/jobs.txt" ]; then log "jobs.txt 없음"; exit 0; fi

export OMP_NUM_THREADS=1 CRO2_NPROCS="${CRO2_NPROCS:-4}" CRO2_NO_PUBLISH=1
ONLY=$(grep -v '^#' "$RUN/jobs.txt" | tr -d '\r' | awk 'NF' | paste -sd, -)
cd "$HERE" || exit 1
log "시작 only=$ONLY nprocs=$CRO2_NPROCS"
nice -n 10 "$PY" cro2_phase2.py --only "$ONLY" >> "$RUN/p2.log" 2>&1 &
PID=$!
while kill -0 "$PID" 2>/dev/null; do
  if ! in_window; then log "16시 — 정지"; stop_all; break; fi
  sleep 30
done
wait "$PID" 2>/dev/null
log "끝 rc=$?"
