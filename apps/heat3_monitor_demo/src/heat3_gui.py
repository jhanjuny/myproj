"""HEAT3-PS 모니터 W3 (데모) — Tkinter GUI + CSV 기록 + 원격 조정.

W1 = 읽기 전용, W2 = W1 + 원격 조정, W3 = W2 + 기록 확장(목표 전류·전압, PID 계수, Run)과 기록 위치
E:\\effuHTcell_log (12/10 사용자 지정). 시뮬레이터로 돌리면 실장비 기록과 섞이지 않게 프로그램 옆 logs\\ 에 쓴다.

화면: 장치별 표(PV·설정 온도·Ic·Uc·전력·상태) + 원격 조정 판 + 온도 그래프 + 히터 전력 그래프.
통신은 별도 스레드 하나에서만 한다(읽기와 쓰기 모두). 장비가 응답하지 않아도 창이 멈추지 않는다.
원격 조정은 '제어 권한 받기'를 누르기 전까지 아무것도 쓰지 않는다. 창을 닫으면 권한을 놓는다.

사용:
  python src/heat3_gui.py                                               # 연결 선택 창부터
  python src/heat3_gui.py --backend sim                                 # 시뮬레이터
  python src/heat3_gui.py --backend tcp --devices "HT=10.10.80.63:1025" # 실장비(랜선)
  python src/heat3_gui.py --backend serial --devices "HT=COM7"          # 실장비(RS232)
"""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import math
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox

from heat3 import connect
from heat3 import protocol as p
from heat3.control import DEFAULT_MAX_SETPOINT, ControlError, Heat3Controller
from heat3.csv_logger import HourlyCsvLogger

APP_TITLE = "HEAT3-PS 모니터 W3 (데모)"
REAL_LOG_DIR = Path(r"E:\effuHTcell_log")   # 실장비 기록 위치 (lab-rheed E 드라이브)
KEEPALIVE = 5.0   # 제어 권한은 10초 넘게 프레임이 없으면 풀린다 — 권한이 있으면 이 간격 이하로 읽는다
# 색: 범주형은 고정 순서(장치 순서대로), 글자는 항상 글자색 — 계열색으로 글자를 칠하지 않는다.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, BAD = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#dc3c3d"
HISTORY = 900   # 그래프에 남기는 표본 수(1초 간격이면 15분)
MIN_SPAN = 120  # 가로축 최소 폭(표본 수)

COLS = [("pv", "PV (℃)", "{:.1f}"), ("sp", "설정 (℃)", "{:.1f}"), ("ic", "Ic (A)", "{:.2f}"),
        ("uc", "Uc (V)", "{:.1f}"), ("power", "전력 (W)", "{:.1f}")]


def _default_log_dir(backend: str | None = None) -> Path:
    """실장비면 E:\\effuHTcell_log (E 드라이브가 없으면 프로그램 옆 logs\\), 시뮬레이터면 프로그램 옆 logs\\."""
    base = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent.parent)
    if backend != "sim" and Path(REAL_LOG_DIR.anchor).exists():
        return REAL_LOG_DIR
    return base / "logs"


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = max(hi - lo, 1e-9)
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step - 1e-9) * step
    return [first + i * step for i in range(int((hi - first) / step + 1e-9) + 1)]


class Chart:
    """선 그래프 하나(축 하나). series: [(이름, 색, 키, 점선 여부)]."""

    def __init__(self, parent, title: str, unit: str, height: int, fixed_range=None):
        self.unit, self.fixed = unit, fixed_range
        ttk.Label(parent, text=title, foreground=INK2).pack(anchor="w", padx=8, pady=(6, 0))
        self.cv = tk.Canvas(parent, height=height, bg="white", highlightthickness=0)
        self.cv.pack(fill="both", expand=True, padx=8)
        self.cv.bind("<Motion>", lambda e: self._set_hover(e.x))
        self.cv.bind("<Leave>", lambda e: self._set_hover(None))
        self.hover_x = None
        self.samples, self.series = [], []

    def _set_hover(self, x):
        self.hover_x = x
        self.draw(self.samples, self.series)

    def draw(self, samples, series):
        self.samples, self.series = samples, series
        cv = self.cv
        cv.delete("all")
        w, h = max(cv.winfo_width(), 300), max(cv.winfo_height(), 80)
        pl, pr, pt, pb = 52, 70, 8, 20
        vals = [s[1][name][key] for s in samples for name, _c, key, _d in series
                if name in s[1] and math.isfinite(s[1][name][key])]
        if self.fixed:
            lo, hi = self.fixed
        elif vals:
            lo, hi = min(vals), max(vals)
            pad = max((hi - lo) * 0.08, 1.0)
            lo, hi = lo - pad, hi + pad
        else:
            lo, hi = 0.0, 1.0

        def y_of(v):
            return h - pb - (h - pt - pb) * (v - lo) / (hi - lo)

        span = max(len(samples), MIN_SPAN) - 1          # 표본이 적을 때도 2분 폭은 유지

        def x_of(i):
            return pl + (w - pl - pr) * i / span

        for t in _nice_ticks(lo, hi):
            y = y_of(t)
            cv.create_line(pl, y, w - pr, y, fill=GRID)
            cv.create_text(pl - 6, y, anchor="e", text=f"{t:g}", fill=INK2, font=("", 8))
        cv.create_line(pl, h - pb, w - pr, h - pb, fill=AXIS)
        cv.create_text(4, pt, anchor="nw", text=self.unit, fill=INK2, font=("", 8))
        if samples:                                     # 시간축: 처음·끝 시각만
            cv.create_text(x_of(0), h - pb + 3, anchor="nw", text=f"{samples[0][0]:%H:%M:%S}",
                           fill=INK2, font=("", 8))
            if x_of(len(samples) - 1) - x_of(0) > 110:  # 두 시각이 겹치지 않을 때만
                cv.create_text(x_of(len(samples) - 1), h - pb + 3, anchor="n",
                               text=f"{samples[-1][0]:%H:%M:%S}", fill=INK2, font=("", 8))

        ends = []
        for name, color, key, dashed in series:
            run, last = [], None
            for i, (_t, data) in enumerate(samples):
                v = data.get(name, {}).get(key, float("nan"))
                if math.isfinite(v):
                    run += [x_of(i), y_of(v)]
                    last = (x_of(i), y_of(v))
                else:                                   # 통신 오류 구간은 선을 끊는다
                    self._line(run, color, dashed)
                    run = []
            self._line(run, color, dashed)
            if last and not dashed:
                ends.append((last[1], last[0], name, color))
        prev_y = -99.0
        for y, x, name, color in sorted(ends):          # 선 끝에 이름표(겹치면 아래로 밀기)
            y_lab = max(y, prev_y + 12)
            prev_y = y_lab
            cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="white", width=2)
            cv.create_text(x + 8, y_lab, anchor="w", text=name, fill=INK, font=("", 8))

        if self.hover_x is not None and samples and pl <= self.hover_x <= w - pr:
            i = min(len(samples) - 1, max(0, round((self.hover_x - pl) / (w - pl - pr) * span)))
            t, data = samples[i]
            x = x_of(i)
            cv.create_line(x, pt, x, h - pb, fill=AXIS)
            rows = [f"{t:%H:%M:%S}"]
            for name, _c, key, dashed in series:
                v = data.get(name, {}).get(key, float("nan"))
                tag = " SP" if dashed else ""
                rows.append(f"{name}{tag}: {v:.1f}" if math.isfinite(v) else f"{name}{tag}: -")
            anchor, tx = ("nw", x + 8) if x < w - pr - 150 else ("ne", x - 8)
            tip = cv.create_text(tx, pt + 4, anchor=anchor, text="\n".join(rows), fill=INK, font=("", 8))
            box = cv.bbox(tip)
            cv.tag_lower(cv.create_rectangle(box[0] - 4, box[1] - 2, box[2] + 4, box[3] + 2,
                                             fill="white", outline=AXIS), tip)

    def _line(self, coords, color, dashed):
        if len(coords) >= 4:
            self.cv.create_line(*coords, fill=color, width=1 if dashed else 2,
                                dash=(4, 3) if dashed else None)


class App:
    def __init__(self, root: tk.Tk, clients, title: str, interval: float, log_dir: Path,
                 max_setpoint: float = DEFAULT_MAX_SETPOINT):
        self.root, self.clients = root, clients
        self.interval = interval
        self.color = {c.name: SERIES[i % len(SERIES)] for i, c in enumerate(clients)}
        self.samples = collections.deque(maxlen=HISTORY)
        self.logger = HourlyCsvLogger(log_dir)
        self.q: queue.Queue = queue.Queue()
        self.last_update: dt.datetime | None = None
        self.log_error = ""
        self.stop = threading.Event()
        # ---- 원격 조정: 장치별 제어기, 명령은 통신 스레드가 처리 ----
        self.ctl = {c.name: Heat3Controller(c, max_setpoint) for c in clients}
        self.cmd_q: queue.Queue = queue.Queue()      # (장치 이름, 메서드 이름, 인자)
        self.ctl_q: queue.Queue = queue.Queue()      # (장치 이름, 성공 여부, 메시지, 권한 여부)
        self.wake = threading.Event()
        self.master = {c.name: False for c in clients}
        self.latest: dict[str, dict] = {}
        root.title(APP_TITLE)
        self._build(title)
        self.worker = threading.Thread(target=self._poll_loop, daemon=True)

    def _build(self, title: str):
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text=title, font=("", 11, "bold")).pack(side="left")
        ttk.Label(top, text="W3 — 제어 권한을 받기 전에는 읽기만 합니다", foreground=INK2).pack(side="right")
        self.fresh_lbl = tk.Label(top, text="갱신 대기 중", fg=INK2)
        self.fresh_lbl.pack(side="right", padx=12)

        tbl = ttk.Frame(self.root, padding=(8, 0))
        tbl.pack(fill="x")
        last = 2 + len(COLS)
        for c, head in enumerate(["", "장치"] + [h for _k, h, _f in COLS] + ["상태"]):
            ttk.Label(tbl, text=head, font=("", 9, "bold")).grid(
                row=0, column=c, padx=6, sticky="e" if 2 <= c < last else "w")
        self.cell, self.state = {}, {}
        for r, cl in enumerate(self.clients, start=1):
            tk.Label(tbl, text="  ", bg=self.color[cl.name]).grid(row=r, column=0, padx=(6, 0), pady=2)
            ttk.Label(tbl, text=cl.name).grid(row=r, column=1, padx=6, sticky="w")
            self.cell[cl.name] = {}
            for c, (key, _h, _f) in enumerate(COLS, start=2):
                lab = tk.Label(tbl, text="-", width=10, anchor="e", font=("Consolas", 11), fg=INK)
                lab.grid(row=r, column=c, padx=6)
                self.cell[cl.name][key] = lab
            self.state[cl.name] = tk.Label(tbl, text="연결 중…", anchor="w", fg=INK2)
            self.state[cl.name].grid(row=r, column=last, padx=6, sticky="w")

        self._build_control()
        self.temp_chart = Chart(self.root, "온도 — 실선 PV, 점선 설정 온도", "℃", 220)
        self.power_chart = Chart(self.root, "히터 전력 (Ic × Uc)", "W", 110)
        self.log_var = tk.StringVar(value=f"기록 폴더: {self.logger.log_dir}")
        ttk.Label(self.root, textvariable=self.log_var, foreground=INK2).pack(anchor="w", padx=8, pady=(4, 8))

    def _build_control(self):
        box = ttk.LabelFrame(self.root, text="원격 조정", padding=8)
        box.pack(fill="x", padx=8, pady=(8, 0))
        names = [c.name for c in self.clients]
        self.ctl_name = tk.StringVar(value=names[0])
        r1 = ttk.Frame(box)
        r1.pack(fill="x")
        ttk.Label(r1, text="장치").pack(side="left")
        pick = ttk.Combobox(r1, textvariable=self.ctl_name, values=names, width=10, state="readonly")
        pick.pack(side="left", padx=(4, 10))
        pick.bind("<<ComboboxSelected>>", lambda e: self._refresh_control())
        self.btn_take = ttk.Button(r1, text="제어 권한 받기", command=self._ask_take)
        self.btn_take.pack(side="left")
        self.btn_release = ttk.Button(r1, text="제어 권한 놓기", command=lambda: self._send("release"))
        self.btn_release.pack(side="left", padx=4)
        self.ctl_state = tk.Label(r1, text="읽기 전용 (제어 권한 없음)", fg=INK2)
        self.ctl_state.pack(side="left", padx=10)

        r2 = ttk.Frame(box)
        r2.pack(fill="x", pady=(6, 0))
        ttk.Label(r2, text="설정 온도").pack(side="left")
        self.sp_entry = ttk.Entry(r2, width=8, justify="right")
        self.sp_entry.pack(side="left", padx=4)
        self.sp_entry.bind("<Return>", lambda e: self._ask_setpoint())
        ttk.Label(r2, text="℃").pack(side="left")
        self.btn_sp = ttk.Button(r2, text="보내기", command=self._ask_setpoint)
        self.btn_sp.pack(side="left", padx=(6, 16))
        self.btn_on = ttk.Button(r2, text="Operate 켜기", command=self._ask_operate_on)
        self.btn_on.pack(side="left")
        self.btn_off = ttk.Button(r2, text="Operate 끄기", command=lambda: self._send("set_operate", False))
        self.btn_off.pack(side="left", padx=4)
        self.btn_run = ttk.Button(r2, text="Run", command=self._ask_run)
        self.btn_run.pack(side="left", padx=(16, 0))
        self.btn_hold = ttk.Button(r2, text="Hold", command=lambda: self._send("set_run", False))
        self.btn_hold.pack(side="left", padx=4)
        limit = next(iter(self.ctl.values())).max_setpoint
        ttk.Label(r2, text=f"프로그램 상한 {limit:g} ℃", foreground=INK2).pack(side="right")

        self.ctl_msg = tk.Label(box, text="앞면 Communication → Remote Control 을 on 으로 바꾼 뒤 "
                                          "'제어 권한 받기'를 누르세요. 켜져 있는 동안 앞면 터치 조작은 잠깁니다.",
                                fg=INK2, anchor="w", justify="left", wraplength=760)
        self.ctl_msg.pack(fill="x", pady=(6, 0))
        self._refresh_control()

    def _refresh_control(self):
        name = self.ctl_name.get()
        on = self.master.get(name, False)
        for b in (self.btn_release, self.btn_sp, self.btn_on, self.btn_off, self.btn_run, self.btn_hold):
            b.state(["!disabled"] if on else ["disabled"])
        self.btn_take.state(["disabled"] if on else ["!disabled"])
        ctl = self.ctl[name]
        if on:
            self.ctl_state.config(text=f"● 제어 중 — 호스트 {ctl.c.host}, 램프 {ctl.ramp_text}", fg=BAD)
        else:
            self.ctl_state.config(text="읽기 전용 (제어 권한 없음)", fg=INK2)

    def _send(self, method: str, *args):
        name = self.ctl_name.get()
        self.ctl_msg.config(text="보내는 중…", fg=INK2)
        self.cmd_q.put((name, method, args))
        self.wake.set()

    def _ask_take(self):
        if messagebox.askokcancel(
                "제어 권한 받기",
                "권한을 받으면 이 프로그램이 설정 온도·Operate·Run/Hold 를 바꿀 수 있습니다.\n\n"
                "• 앞면 Communication → Remote Control 이 on 이어야 합니다.\n"
                "• 앞면 Communication → Host Address 에 이 PC 가 골라져 있어야 합니다.\n"
                "• Remote Control 이 on 인 동안 이 프로그램을 닫으면 10초 뒤 장치가 스스로 로컬로 돌아갑니다.\n"
                "• 그동안 앞면 터치로는 값을 바꿀 수 없습니다.\n"
                "• 창을 닫거나 '제어 권한 놓기'를 누르면 권한을 놓습니다.\n\n받을까요?",
                icon="warning", default="cancel", parent=self.root):
            self._send("take_control")

    def _now(self, key: str) -> str:
        d = self.latest.get(self.ctl_name.get())
        v = d.get(key, float("nan")) if d else float("nan")
        return f"{v:.1f} ℃" if math.isfinite(v) else "알 수 없음"

    def _ask_setpoint(self):
        ctl = self.ctl[self.ctl_name.get()]
        try:
            v = ctl.check_setpoint(self.sp_entry.get().strip())
        except ControlError as e:
            messagebox.showerror("설정 온도", str(e), parent=self.root)
            return
        if messagebox.askokcancel(
                "설정 온도 보내기",
                f"지금 설정 {self._now('sp')} · PV {self._now('pv')}\n→ 새 설정 {v:g} ℃\n\n"
                f"장치 램프: {ctl.ramp_text} (이 속도로 천천히 바뀝니다)\n\n보낼까요?",
                icon="warning", default="cancel", parent=self.root):
            self._send("set_setpoint", v)

    def _ask_operate_on(self):
        if messagebox.askokcancel(
                "Operate 켜기",
                f"Operate 를 켜면 설정 온도({self._now('sp')})를 향해 가열을 시작합니다.\n\n켤까요?",
                icon="warning", default="cancel", parent=self.root):
            self._send("set_operate", True)

    def _ask_run(self):
        if messagebox.askokcancel(
                "Run", f"Run 을 누르면 설정 온도({self._now('sp')})를 향한 램프를 이어 갑니다.\n\n계속할까요?",
                default="cancel", parent=self.root):
            self._send("set_run", True)

    # ---- 통신 스레드 ----
    def _run_commands(self):
        while True:
            try:
                name, method, args = self.cmd_q.get_nowait()
            except queue.Empty:
                return
            ctl = self.ctl[name]
            try:
                msg, ok = getattr(ctl, method)(*args), True
            except ControlError as e:
                msg, ok = str(e), False
            except Exception as e:  # noqa: BLE001
                msg, ok = f"내부 오류: {e}", False
            self.ctl_q.put((name, ok, msg, ctl.is_master))

    def _poll_loop(self):
        while not self.stop.is_set():
            self._run_commands()
            now = dt.datetime.now()
            try:
                self.q.put((now, [c.read() for c in self.clients]))
            except Exception as e:  # noqa: BLE001  (스레드가 죽어 값이 멈추는 일을 막는다)
                self.q.put((now, e))
            holding = any(ctl.is_master for ctl in self.ctl.values())
            self.wake.wait(min(self.interval, KEEPALIVE) if holding else self.interval)
            self.wake.clear()

    # ---- 화면 갱신(메인 스레드) ----
    def _drain(self):
        try:
            self._drain_once()
        finally:                                    # 어떤 오류가 나도 갱신은 계속 예약한다
            self._show_freshness()
            self.root.after(200, self._drain)

    def _show_freshness(self):
        if self.last_update is None:
            return
        age = (dt.datetime.now() - self.last_update).total_seconds()
        stale = age > max(5.0, 3 * self.interval)
        self.fresh_lbl.config(
            text=(f"⚠ {age:.0f}초째 갱신 없음" if stale else f"마지막 갱신 {self.last_update:%H:%M:%S}"),
            fg=BAD if stale else INK2)

    def _drain_control(self):
        while True:
            try:
                name, ok, msg, is_master = self.ctl_q.get_nowait()
            except queue.Empty:
                return
            self.master[name] = is_master
            stamp = dt.datetime.now().strftime("%H:%M:%S")
            self.ctl_msg.config(text=f"[{stamp}] {name}: {'' if ok else '✕ '}{msg}", fg=INK if ok else BAD)
            self._refresh_control()

    def _drain_once(self):
        self._drain_control()
        fresh = False
        while True:
            try:
                now, rows = self.q.get_nowait()
            except queue.Empty:
                break
            if isinstance(rows, Exception):
                for lab in self.state.values():
                    lab.config(text=f"✕ 내부 오류: {rows}"[:60], fg=BAD)
                continue
            fresh = True
            self.last_update = now
            self.samples.append((now, {d["name"]: d for d in rows}))
            for d in rows:
                self.latest[d["name"]] = d
                try:
                    self.logger.write(d, now)
                    self.log_error = ""
                except OSError as e:
                    self.log_error = f"⚠ 기록 실패: {e}"
                for key, _h, fmt in COLS:
                    v = d[key]
                    self.cell[d["name"]][key].config(text=fmt.format(v) if math.isfinite(v) else "-")
                text, bad = state_text(d)
                self.state[d["name"]].config(text=text, fg=BAD if bad else INK2)
        if fresh:
            self.log_var.set(self.log_error or f"기록: {self.logger.current_path}")
            samples = list(self.samples)
            temp = [s for n in self.color for s in ((n, self.color[n], "pv", False),
                                                    (n, self.color[n], "sp", True))]
            self.temp_chart.draw(samples, temp)
            self.power_chart.draw(samples, [(n, self.color[n], "power", False) for n in self.color])

    def run(self, duration: float = 0.0):
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.worker.start()
        self.root.after(200, self._drain)
        if duration > 0:
            self.root.after(int(duration * 1000), self.close)
        self.root.mainloop()

    def close(self):
        if self.stop.is_set():
            return
        self.stop.set()
        self.wake.set()
        self.worker.join(timeout=3.0)
        if not self.worker.is_alive():               # 통신 스레드가 멈춘 뒤에만 같은 연결을 쓴다
            for ctl in self.ctl.values():            # 창을 닫으면 제어 권한을 놓는다
                if ctl.is_master:
                    try:
                        ctl.release()
                    except ControlError:
                        pass                         # 못 놓아도 10초 뒤 장치가 스스로 푼다
        self.logger.close()
        for c in self.clients:
            c.t.close()
        self.root.destroy()


def state_text(d: dict) -> tuple[str, bool]:
    """표의 '상태' 칸 글자와, 빨갛게 표시할지 여부."""
    if not d["ok"]:
        return "✕ 통신 오류: " + d["error"][:44], True
    if d["errors"]:
        return "✕ 오류 " + ", ".join(p.status_text(c) for c in d["errors"]), True
    base = f"{'가열 중' if d['operate'] else '대기(Operate 꺼짐)'} · {d['heating']} · {d['mode']}"
    if d["pv_unit"] != "℃":
        base += f" · PV 단위 {d['pv_unit']}"
    if d["warnings"]:
        base += "  ⚠ " + ", ".join(p.status_text(c) for c in d["warnings"])
    return base, False


def connect_dialog():
    """인자 없이 실행했을 때: 연결 방식 선택 창. Namespace 또는 None(취소)."""
    try:
        from serial.tools import list_ports
        ports = [x.device for x in list_ports.comports()]
    except Exception:  # noqa: BLE001  (pyserial 미설치 포함)
        ports = []
    dlg = tk.Tk()
    dlg.title(APP_TITLE + " - 연결")
    f = ttk.Frame(dlg, padding=14)
    f.pack(fill="both", expand=True)
    mode = tk.StringVar(value="tcp")
    ttk.Label(f, text="연결 방식을 선택하세요", font=("", 11, "bold")).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

    ttk.Radiobutton(f, text="실장비 — 랜선 (뒷면 ETH 포트)", variable=mode, value="tcp").grid(row=1, column=0, columnspan=4, sticky="w")
    ttk.Label(f, text="   IP").grid(row=2, column=0, sticky="e")
    host = ttk.Entry(f, width=16)
    host.insert(0, "10.10.80.63")
    host.grid(row=2, column=1, sticky="w")
    ttk.Label(f, text="  포트").grid(row=2, column=2, sticky="e")
    tcp_port = ttk.Entry(f, width=8)
    tcp_port.insert(0, str(connect.DEFAULT_TCP_PORT))
    tcp_port.grid(row=2, column=3, sticky="w")

    ttk.Radiobutton(f, text="실장비 — COM 포트 (뒷면 RS232/485)", variable=mode, value="serial").grid(row=3, column=0, columnspan=4, sticky="w", pady=(8, 0))
    ttk.Label(f, text="   포트").grid(row=4, column=0, sticky="e")
    port = ttk.Combobox(f, width=10, values=ports)
    port.grid(row=4, column=1, sticky="w")
    ttk.Label(f, text="  속도").grid(row=4, column=2, sticky="e")
    baud = ttk.Combobox(f, width=8, values=["2400", "4800", "9600", "19200", "38400", "57600", "115200"])
    baud.set(str(connect.DEFAULT_BAUD))
    baud.grid(row=4, column=3, sticky="w")

    ttk.Radiobutton(f, text="시뮬레이터 (장비 없이 연습)", variable=mode, value="sim").grid(row=5, column=0, columnspan=4, sticky="w", pady=(8, 0))

    ttk.Separator(f).grid(row=6, column=0, columnspan=4, sticky="ew", pady=10)
    ttk.Label(f, text="표시 이름").grid(row=7, column=0, sticky="e")
    name = ttk.Entry(f, width=16)
    name.insert(0, "HEAT3")
    name.grid(row=7, column=1, sticky="w")
    ttk.Label(f, text="장치 화면의 Setup Menu → Communication 에서\nInterface 와 IP·TCP server port 를 확인하세요.",
              foreground=INK2, justify="left").grid(row=8, column=0, columnspan=4, sticky="w", pady=(8, 0))
    result = {}

    def start():
        m, nm = mode.get(), name.get().strip() or "HEAT3"
        try:                                   # 고른 방식의 칸만 검사한다
            if "," in nm or "=" in nm:
                raise ValueError("표시 이름에는 쉼표(,)와 등호(=)를 쓸 수 없습니다")
            if m == "tcp" and not host.get().strip():
                raise ValueError("장치 IP를 적으세요 (예: 10.10.80.63)")
            if m == "tcp" and not tcp_port.get().strip().isdigit():
                raise ValueError("포트는 숫자로 적으세요 (예: 1025)")
            if m == "serial" and not port.get().strip():
                raise ValueError("COM 포트를 고르세요 (예: COM7)")
            if m == "serial" and not baud.get().strip().isdigit():
                raise ValueError("속도는 숫자로 적으세요 (예: 57600)")
        except ValueError as e:
            messagebox.showerror("입력 오류", str(e), parent=dlg)
            return
        devices = {"tcp": f"{nm}={host.get().strip()}:{tcp_port.get().strip()}",
                   "serial": f"{nm}={port.get().strip()}", "sim": nm}[m]
        result["args"] = argparse.Namespace(
            backend=m, devices=devices, tcp_port=connect.DEFAULT_TCP_PORT,
            baud=int(baud.get()) if m == "serial" else connect.DEFAULT_BAUD,
            addr=p.DEVICE_ADDR, wire_unit="kelvin", interval=1.0, log_dir=None, duration=0.0,
            max_setpoint=DEFAULT_MAX_SETPOINT)
        dlg.destroy()

    ttk.Button(f, text="연결", command=start).grid(row=9, column=0, columnspan=4, pady=(12, 0), sticky="ew")
    dlg.mainloop()
    return result.get("args")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prevac HEAT3-PS 모니터 W3 (데모, 원격 조정·기록 포함)")
    connect.add_connection_args(ap)
    ap.add_argument("--interval", type=float, default=1.0, help="읽는 간격[초]")
    ap.add_argument("--max-setpoint", type=float, default=DEFAULT_MAX_SETPOINT,
                    help=f"보낼 수 있는 설정 온도 상한[℃] (기본 {DEFAULT_MAX_SETPOINT:g})")
    ap.add_argument("--log-dir", default=None, help="CSV 기록 폴더 (기본: 실장비 E:\\effuHTcell_log, 시뮬레이터는 프로그램 옆 logs/)")
    ap.add_argument("--duration", type=float, default=0.0, help="이 시간[초] 뒤 자동 종료 (시험용)")
    args = ap.parse_args(argv)
    if args.backend is None:           # 더블클릭 실행: 연결 선택 창부터
        args = connect_dialog()
        if args is None:
            return 0

    root = tk.Tk()
    try:
        clients = connect.make_clients(args)
    except ImportError:
        root.withdraw()
        messagebox.showerror("연결 실패", "COM 포트 연결에는 pyserial 이 필요합니다.\n\n"
                                          "명령 창에서:  python -m pip install pyserial\n"
                                          "(랜선 연결과 시뮬레이터는 없어도 됩니다)")
        return 2
    except Exception as e:  # noqa: BLE001
        root.withdraw()
        messagebox.showerror("연결 실패", f"{e}\n\n랜선·IP·포트(장치 메뉴의 TCP server port)를 확인하거나\n"
                                          "시뮬레이터로 실행해 보세요.")
        return 2
    log_dir = Path(args.log_dir) if args.log_dir else _default_log_dir(args.backend)
    App(root, clients, connect.describe(args), args.interval, log_dir,
        getattr(args, "max_setpoint", DEFAULT_MAX_SETPOINT)).run(args.duration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
