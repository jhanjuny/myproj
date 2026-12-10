"""W2 제어 기능 시험 — 장비 없이(시뮬레이터) 실행한다."""
import math
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from heat3 import protocol as p                                   # noqa: E402
from heat3.client import Heat3Client                              # noqa: E402
from heat3.control import (ControlError, Heat3Controller, build_register,  # noqa: E402
                           build_write, master_bits, unique_id)
from heat3.simulator import SimHeat3                              # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.1
        return self.t


def _setup(**kw):
    sim = SimHeat3(standby=200.0, clock=FakeClock(), **kw)
    client = Heat3Client(sim, "HT")
    return sim, client, Heat3Controller(client, max_setpoint=1500.0, uid="TEST-PC")


def _writes(sim):
    return [r for r in sim.sent if r[4] & 0x80]


# ---- 프레임 ----
def test_master_frame_matches_manual_example():
    # 매뉴얼 6.3.3: TX: BB 01 C8 01 FF F1 01 BB
    assert build_write(p.MASTER, 1) == bytes.fromhex("BB 01 C8 01 FF F1 01 BB")


def test_register_frame_matches_manual_example():
    # 매뉴얼 그림 6.4: TX: BB 0A C8 FF 7F F0 'PrevacTerm' 39
    assert build_register("PrevacTerm") == bytes.fromhex("BB 0A C8 FF 7F F0 50 72 65 76 61 63 54 65 72 6D 39")


def test_setpoint_frame_layout():
    f = build_write(p.SETPOINT_T, 773.15, host=0x05)
    assert f[:7] == bytes([0xBB, 0x09, 0xC8, 0x05, 0xC1, 0x1B, 0x01])
    assert struct.unpack(">d", f[7:15])[0] == pytest.approx(773.15)
    assert f[-1] == sum(f[1:-1]) & 0xFF


@pytest.mark.parametrize("order", [0x4127, 0x4128, 0x410C, 0x410B, 0x4132, 0x412E, 0x7F0C, 0x0901,
                                   0x411C, 0xC11B, 0xFFF1])
def test_only_whitelisted_writes_can_be_built(order):
    with pytest.raises(ValueError):
        build_write(order, 1)


def test_write_values_are_checked():
    with pytest.raises(ValueError):
        build_write(p.SETPOINT_T, math.nan)
    with pytest.raises(ValueError):
        build_write(p.OPERATE, 2)


def test_read_builder_still_refuses_writes():
    with pytest.raises(ValueError):
        p.build_read(p.SETPOINT_T | p.WRITE_BIT)


def test_master_bits():
    assert master_bits(0b01110) == {"master": False, "can_take": True, "remote": True,
                                    "registered": True, "other_master": False}


def test_unique_id_is_ascii_and_short():
    uid = unique_id()
    assert uid.startswith("HEAT3W2-") and len(uid) <= 32 and uid.isascii()


# ---- 제어 흐름 ----
def test_take_control_set_setpoint_and_release():
    sim, client, ctl = _setup()
    msg = ctl.take_control()
    assert ctl.is_master and sim.master == client.host == 1
    assert "1 " in msg or "호스트 1" in msg
    ctl.set_setpoint(500.0)
    assert sim.manual_sp == pytest.approx(500.0)
    ctl.set_operate(False)
    assert sim.operate is False
    ctl.set_run(False)
    assert sim.run is False
    ctl.release()
    assert not ctl.is_master and sim.master is None


def test_reads_use_registered_host_number():
    """권한은 10초 안에 프레임이 와야 유지된다 — 감시 읽기도 등록 번호로 보내야 한다."""
    sim, client, ctl = _setup()
    sim.hosts["OTHER"] = 1                       # 다른 PC 가 먼저 등록해 1번을 가짐
    ctl.take_control()
    assert client.host == 2
    sim.sent.clear()
    client.read()
    assert sim.sent and all(r[3] == 2 for r in sim.sent)


def test_local_mode_is_explained():
    sim, _client, ctl = _setup(remote=False)
    with pytest.raises(ControlError, match="Remote Control"):
        ctl.take_control()
    assert not ctl.is_master


def test_other_master_blocks_take_control():
    sim, _client, ctl = _setup()
    sim.hosts["OTHER"] = 1
    sim.master = 1
    with pytest.raises(ControlError, match="다른 호스트"):
        ctl.take_control()
    assert sim.master == 1 and not ctl.is_master


def test_setpoint_over_program_limit_sends_nothing():
    sim, _client, ctl = _setup()
    ctl.take_control()
    sim.sent.clear()
    with pytest.raises(ControlError, match="상한"):
        ctl.set_setpoint(1600.0)
    for bad in ("abc", "nan", "inf", -5):
        with pytest.raises(ControlError):
            ctl.set_setpoint(bad)
    assert _writes(sim) == []
    assert sim.manual_sp is None


def test_no_write_without_master():
    sim, _client, ctl = _setup()
    for call in (lambda: ctl.set_setpoint(300), lambda: ctl.set_operate(True), lambda: ctl.set_run(True)):
        with pytest.raises(ControlError, match="제어 권한"):
            call()
    assert _writes(sim) == []


def test_zero_ramp_refuses_setpoint():
    sim, _client, ctl = _setup()
    ctl.take_control()
    sim.ramp = 0.0
    sim.sent.clear()
    with pytest.raises(ControlError, match="램프"):
        ctl.set_setpoint(300.0)
    assert _writes(sim) == []


def test_device_rejecting_setpoint_write_is_reported():
    """매뉴얼 표는 0x411B 를 읽기 전용으로 적는다 — 실장비가 거부하면 그대로 알린다."""
    sim, _client, ctl = _setup(setpoint_readonly=True)
    ctl.take_control()
    with pytest.raises(ControlError, match="읽기 전용"):
        ctl.set_setpoint(300.0)


def test_lost_permission_on_device_side_is_reported():
    sim, _client, ctl = _setup()
    ctl.take_control()
    sim.master = None                            # 10초 넘게 끊겨 장치가 권한을 회수한 상황
    with pytest.raises(ControlError, match="제어 권한이 없습니다"):
        ctl.set_setpoint(300.0)
    assert ctl.is_master is False                # 화면이 '받기'를 다시 열 수 있게


def test_setpoint_ramps_toward_written_value():
    sim, client, ctl = _setup()
    ctl.take_control()
    ctl.set_setpoint(260.0)
    for _ in range(40):                          # FakeClock: 호출마다 0.1 s
        client.read()
    assert sim.sp == pytest.approx(260.0, abs=1e-6)


def test_host_not_selected_on_panel_is_explained():
    """12/10 실장비: 앞면 Host Address 에 고른 호스트가 아니면 권한 요청이 0x98(로컬)로 거절됐다."""
    sim, client, ctl = _setup()
    sim.hosts["RAPID"] = 1
    sim.selected = 1
    with pytest.raises(ControlError, match="Host Address") as e:
        ctl.take_control()
    assert "호스트 2" in str(e.value) and "TEST-PC" in str(e.value)
    assert not ctl.is_master and sim.master is None


def test_host_selected_on_panel_takes_control():
    sim, client, ctl = _setup()
    sim.hosts["RAPID"] = 1
    sim.selected = 2
    ctl.take_control()
    assert ctl.is_master and sim.master == 2


def test_reject_098_names_host_selection():
    sim, client, ctl = _setup()
    ctl.take_control()
    sim.remote = False
    with pytest.raises(ControlError, match="Host Address"):
        ctl.set_operate(False)
