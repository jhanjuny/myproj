"""장비 없이 도는 테스트. 실행: python -m pytest tests -q"""
import datetime as dt
import math
import socket
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from heat3 import protocol as p                      # noqa: E402
from heat3.client import Heat3Client, KELVIN         # noqa: E402
from heat3.csv_logger import HourlyCsvLogger         # noqa: E402
from heat3.simulator import SimHeat3                 # noqa: E402
from heat3.transport import TcpTransport             # noqa: E402
from heat3 import connect                            # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# ---- 프레임: 매뉴얼 6.3 예시 ----
def test_read_request_matches_manual_example():
    assert p.build_read(0x0101, 1) == bytes.fromhex("BB 01 C8 01 01 01 01 CD")
    assert p.build_read(0x0101, 2) == bytes.fromhex("BB 01 C8 01 01 01 02 CE")


def test_response_from_manual_example_decodes():
    raw = bytes.fromhex("BB 09 C8 01 01 01 01 3F B0 00 00 00 00 00 00 C4")
    assert p.as_double(0x0101, p.parse_response(raw, 0x0101)) == pytest.approx(6.25e-2)


def test_response_without_index_echo_decodes():
    """TMC13 실장비가 보낸 모양(값 8바이트만)도 읽힌다."""
    raw = bytes.fromhex("BB 08 C8 01 02 01 41 56 CF 3E DD 70 A3 D7 3F")
    assert p.as_double(0x0201, p.parse_response(raw, 0x0201)) == pytest.approx(5979387.46, abs=1)


@pytest.mark.parametrize("order", [0x8706, 0xC101, 0xFFF1, 0xFF06, 0x8207])
def test_write_orders_are_refused(order):
    with pytest.raises(ValueError, match="읽기 전용"):
        p.build_read(order)


def test_bad_crc_and_wrong_order_are_rejected():
    good = p.build_response(p.IC_ACTUAL, p.double_bytes(3.2))
    bad = good[:-1] + bytes([good[-1] ^ 1])
    with pytest.raises(p.ProtocolError, match="CRC"):
        p.parse_response(bad, p.IC_ACTUAL)
    with pytest.raises(p.ProtocolError, match="다른 주문"):
        p.parse_response(good, p.UC_ACTUAL)


def test_reject_code_is_explained():
    with pytest.raises(p.ProtocolError, match="잘못된 인자"):
        p.as_double(p.TC_TEMP, b"\x05\x93")


# ---- 클라이언트 + 시뮬레이터 ----
@pytest.mark.parametrize("echo", [False, True])
def test_client_reads_in_celsius_for_both_layouts(echo):
    sim = SimHeat3(standby=200.0, echo_index=echo, clock=FakeClock())
    d = Heat3Client(sim, "HT").read()
    assert d["ok"], d["error"]
    assert d["pv"] == pytest.approx(200.0) and d["sp"] == pytest.approx(200.0)
    assert d["power"] == pytest.approx(d["ic"] * d["uc"])
    assert d["operate"] is True and d["mode"] == "PID 자동" and d["heating"] == "RES"
    assert d["errors"] == [] and d["warnings"] == []


def test_wire_unit_asis_keeps_raw_value():
    sim = SimHeat3(standby=200.0, clock=FakeClock())
    d = Heat3Client(sim, "HT", wire_kelvin=False).read()
    assert d["pv"] == pytest.approx(200.0 + KELVIN)


@pytest.mark.parametrize("echo", [False, True])
def test_status_codes_are_read(echo):
    sim = SimHeat3(echo_index=echo, warnings=(0x4183, 0x4184), errors=(0x4103,), clock=FakeClock())
    d = Heat3Client(sim).read()
    assert d["ok"] and d["errors"] == [0x4103] and d["warnings"] == [0x4183, 0x4184]
    assert "외부 인터락" in p.status_text(d["warnings"][0])


def test_silent_device_gives_error_row_not_exception():
    sim = SimHeat3(clock=FakeClock())
    sim.silent = True
    d = Heat3Client(sim).read()
    assert not d["ok"] and "응답 없음" in d["error"] and math.isnan(d["pv"])


def test_only_read_orders_go_on_the_wire():
    sim = SimHeat3(warnings=(0x4183,), clock=FakeClock())
    c = Heat3Client(sim)
    c.read()
    c.probe()
    assert sim.sent
    for frame in sim.sent:
        _dev, _host, order, data = p.split_frame(frame)
        assert order & p.WRITE_BIT == 0 and len(data) == 1


def test_probe_lists_raw_bytes_and_celsius():
    text = "\n".join(Heat3Client(SimHeat3(standby=200.0, clock=FakeClock()), "HT").probe())
    assert "200.00 ℃" in text and "'HEAT3-PS'" in text and "읽기 실패" not in text


def test_simulator_ramps_up_and_back():
    clock = FakeClock()
    sim = SimHeat3(standby=200.0, target=1100.0, ramp_per_s=30.0, hold_s=25.0, clock=clock)
    c = Heat3Client(sim)
    seen = {}
    for t in range(0, 101):
        clock.t = float(t)
        seen[t] = c.read()
    assert seen[2]["pv"] == pytest.approx(200.0, abs=1)
    assert seen[50]["pv"] == pytest.approx(1100.0, abs=15) and seen[50]["power"] > seen[2]["power"]
    assert seen[100]["pv"] == pytest.approx(200.0, abs=15)


def test_late_answer_to_earlier_request_is_skipped():
    """시간 초과 뒤 늦게 온 이전 응답이 섞여 있어도 보낸 주문의 응답을 골라낸다."""
    from heat3.transport import Transport
    stale = p.build_response(p.SETPOINT_T, b"" + p.double_bytes(273.15))
    good = p.build_response(p.PROCESS_VALUE, b"" + p.double_bytes(295.45))
    buf = bytearray(stale + good)

    def read(n):
        out = bytes(buf[:n])
        del buf[:n]
        return out

    want = p.build_read(p.PROCESS_VALUE)
    raw = Transport._collect_matching(read, lambda r: r[4:6] == want[4:6])
    assert p.as_double(p.PROCESS_VALUE, p.parse_response(raw, p.PROCESS_VALUE)) == pytest.approx(295.45)


def test_frames_captured_from_real_device():
    """2026-12-09 실장비(HEAT3-PS, 10.10.80.63:1025)에서 받은 그대로."""
    pv = bytes.fromhex("BB 09 C8 01 41 3A 01 40 72 77 33 33 33 33 33 76")
    assert p.as_double(p.PROCESS_VALUE, p.parse_response(pv, p.PROCESS_VALUE)) - KELVIN == pytest.approx(22.3, abs=0.01)
    sp = bytes.fromhex("BB 09 C8 01 41 1B 01 40 71 12 66 66 66 66 66 F0")
    assert p.as_double(p.SETPOINT_T, p.parse_response(sp, p.SETPOINT_T)) - KELVIN == pytest.approx(0.0, abs=0.01)
    op = bytes.fromhex("BB 02 C8 01 41 01 01 00 0E")
    assert p.as_byte(p.OPERATE, p.parse_response(op, p.OPERATE)) == 0
    st = bytes.fromhex("BB 02 C8 01 7F 50 00 00 9A")
    assert p.as_pair(p.DEVICE_STATUS, p.parse_response(st, p.DEVICE_STATUS)) == (0, 0)
    sn = bytes.fromhex("BB 0D C8 01 7F 02 30 30 30 30 30 30 30 30 31 30 31 33 38 D4")
    assert p.as_text(p.parse_response(sn, p.SERIAL_NUMBER)) == "0000000010138"


# ---- 기록 ----
def test_csv_rotates_by_hour(tmp_path):
    d = Heat3Client(SimHeat3(warnings=(0x4183,), clock=FakeClock()), "HT").read()
    log = HourlyCsvLogger(tmp_path)
    log.write(d, dt.datetime(2026, 12, 9, 10, 59, 59))
    log.write(d, dt.datetime(2026, 12, 9, 11, 0, 0))
    log.close()
    files = sorted(f.name for f in tmp_path.glob("*.csv"))
    assert files == ["HEAT3_20261209_1000.csv", "HEAT3_20261209_1100.csv"]
    head, row = (tmp_path / files[0]).read_text(encoding="utf-8-sig").splitlines()
    assert head.split(",")[:3] == ["timestamp", "device", "pv"] and row.endswith(",4183,1")


# ---- 연결 옵션 ----
def test_device_list_parsing():
    assert connect.parse_devices("HT=10.10.80.63:1025, LT=10.10.80.64", "tcp") == [
        ("HT", "10.10.80.63:1025"), ("LT", "10.10.80.64")]
    assert connect.parse_devices("10.10.80.63", "tcp") == [("HEAT3", "10.10.80.63")]
    assert connect.parse_devices(None, "sim") == [("HEAT3", "")]
    assert connect.parse_devices("HT,LT", "sim") == [("HT", ""), ("LT", "")]
    with pytest.raises(ValueError):
        connect.parse_devices(None, "tcp")
    with pytest.raises(ValueError):
        connect.parse_devices("A=1.1.1.1,A=1.1.1.2", "tcp")


# ---- TCP: 로컬 소켓으로 실제 전송 경로 확인 ----
def _serve(sim: SimHeat3, drop_after: int = 0):
    """sim 을 TCP 서버로 세운다. drop_after>0 이면 그만큼 답한 뒤 접속을 한 번 끊는다."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    state = {"answered": 0, "dropped": False}

    def run():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                buf = b""
                while True:
                    try:
                        chunk = conn.recv(64)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf += chunk
                    while len(buf) >= 2 and len(buf) >= 7 + buf[1]:
                        frame, buf = buf[:7 + buf[1]], buf[7 + buf[1]:]
                        conn.sendall(sim.exchange(frame))
                        state["answered"] += 1
                    if drop_after and not state["dropped"] and state["answered"] >= drop_after:
                        state["dropped"] = True
                        break

    threading.Thread(target=run, daemon=True).start()
    return srv, srv.getsockname()[1]


def test_tcp_transport_roundtrip():
    srv, port = _serve(SimHeat3(standby=200.0, clock=FakeClock()))
    try:
        t = TcpTransport("127.0.0.1", port, timeout=1.0)
        d = Heat3Client(t, "HT").read()
        t.close()
    finally:
        srv.close()
    assert d["ok"], d["error"]
    assert d["pv"] == pytest.approx(200.0)


def test_tcp_reconnects_after_drop():
    srv, port = _serve(SimHeat3(standby=200.0, clock=FakeClock()), drop_after=3)
    try:
        t = TcpTransport("127.0.0.1", port, timeout=1.0)
        c = Heat3Client(t, "HT")
        results = [c.read()["ok"] for _ in range(4)]
        t.close()
    finally:
        srv.close()
    assert results[0] is False          # 읽는 도중 끊김
    assert results[-1] is True          # 다음 주기에 스스로 다시 붙음


def test_tcp_recovers_when_device_answers_one_behind():
    """실장비처럼 연결 안에서 답이 한 칸씩 밀리면, 다시 접속해 맞는 답을 되찾는다."""
    sim = SimHeat3(standby=200.0, clock=FakeClock())
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    conns = {"n": 0}

    def run():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            conns["n"] += 1
            lagging = conns["n"] == 1        # 첫 연결만 어긋난 상태
            queue, buf = [], b""
            with conn:
                while True:
                    try:
                        chunk = conn.recv(64)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf += chunk
                    while len(buf) >= 2 and len(buf) >= 7 + buf[1]:
                        frame, buf = buf[:7 + buf[1]], buf[7 + buf[1]:]
                        queue.append(sim.exchange(frame))
                        if not lagging or len(queue) > 1:
                            conn.sendall(queue.pop(0))

    threading.Thread(target=run, daemon=True).start()
    try:
        t = TcpTransport("127.0.0.1", port, timeout=0.3)
        c = Heat3Client(t, "HT")
        first, second = c.read(), c.read()
        t.close()
    finally:
        srv.close()
    assert first["ok"] is False
    assert second["ok"] is True, second["error"]
    assert second["pv"] == pytest.approx(200.0)
    assert conns["n"] == 2


def test_read_includes_targets_and_pid():
    d = Heat3Client(SimHeat3(clock=FakeClock()), "HT").read()
    assert d["ok"], d["error"]
    assert (d["pid_p"], d["pid_i"], d["pid_d"]) == (25.0, 118.0, 10.0)
    assert d["uc_target"] == 0.0 and d["ic_target"] == pytest.approx(d["ic"])
    assert d["run"] is True


def test_csv_has_w3_columns(tmp_path):
    d = Heat3Client(SimHeat3(clock=FakeClock()), "HT").read()
    log = HourlyCsvLogger(tmp_path)
    log.write(d, dt.datetime(2026, 12, 10, 12, 0, 0))
    log.close()
    head, row = (tmp_path / "HEAT3_20261210_1200.csv").read_text(encoding="utf-8-sig").splitlines()
    cols = head.split(",")
    for c in ("pv", "setpoint_C", "ic_A", "uc_V", "ic_target_A", "uc_target_V", "pid_P", "pid_I", "pid_D", "run"):
        assert c in cols
    vals = dict(zip(cols, row.split(",")))
    assert vals["pid_I"] == "118.0" and vals["run"] == "1"
