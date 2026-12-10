"""읽은 값을 1시간 단위 CSV 로 기록 (TMC13 로거와 같은 방식).

파일명: <log_dir>/HEAT3_<YYYYMMDD>_<HH00>.csv — 시간이 바뀌면 새 파일.
"""
from __future__ import annotations
import csv
import datetime as dt
from pathlib import Path

# pv = 실제 온도(앞면 큰 숫자), setpoint_C = 목표 온도, ic/uc = 실제 전류·전압, *_target = 장치가 내려는
# 전류·전압(PID 자동이면 PID 가 정함), pid_P/I/D = T 모드 PID 계수, operate/run = 1 켜짐·Run, mode = 운전 방식.
COLUMNS = ["timestamp", "device", "pv", "pv_unit", "setpoint_C", "ic_A", "uc_V", "power_W",
           "ic_target_A", "uc_target_V", "pid_P", "pid_I", "pid_D",
           "operate", "run", "mode", "errors", "warnings", "ok"]


class HourlyCsvLogger:
    def __init__(self, log_dir: Path | str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._bucket: str | None = None
        self._file = None
        self._writer = None
        self.current_path: Path | None = None

    def _rotate(self, now: dt.datetime) -> None:
        bucket = now.strftime("%Y%m%d_%H00")
        if bucket == self._bucket:
            return
        self._bucket = bucket
        if self._file is not None:
            self._file.close()
        self.current_path = self.log_dir / f"HEAT3_{bucket}.csv"
        is_new = not self.current_path.exists()
        self._file = open(self.current_path, "a", newline="", encoding="utf-8-sig")
        self._writer = csv.writer(self._file)
        if is_new:
            self._writer.writerow(COLUMNS)

    def write(self, d: dict, now: dt.datetime | None = None) -> None:
        now = now or dt.datetime.now()
        self._rotate(now)
        num = lambda v: "" if v != v else round(v, 4)                     # noqa: E731  (NaN → 빈칸)
        codes = lambda cs: " ".join(f"{c:04X}" for c in cs)               # noqa: E731
        self._writer.writerow([
            now.strftime("%Y-%m-%d %H:%M:%S"), d["name"], num(d["pv"]), d["pv_unit"], num(d["sp"]),
            num(d["ic"]), num(d["uc"]), num(d["power"]),
            num(d["ic_target"]), num(d["uc_target"]), num(d["pid_p"]), num(d["pid_i"]), num(d["pid_d"]),
            "" if d["operate"] is None else int(d["operate"]),
            "" if d.get("run") is None else int(d["run"]), d["mode"],
            codes(d["errors"]), codes(d["warnings"]), int(bool(d["ok"])),
        ])
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
