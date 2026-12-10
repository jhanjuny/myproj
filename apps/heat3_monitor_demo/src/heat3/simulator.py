"""가상 HEAT3-PS — 장비 없이 프로그램을 돌려 보기 위한 것. 실제 프레임 단위로 응답한다.

동작: 4초 대기 → 설정 온도를 목표까지 올림 → 유지 → 대기 온도로 내림 → 반복.
PV 는 설정 온도를 시정수 3초로 따라가고, 전류·전압은 온도에 맞춰 만든 값이다(물리 모델 아님).
W2 제어: Remote Control 모드(remote), 호스트 등록, 제어 권한, 설정 온도·Operate·Run/Hold 쓰기를 흉내 낸다.
설정 온도를 한 번 쓰면 자동 반복을 멈추고 그 값을 향해 램프한다.
"""
from __future__ import annotations
import math
import struct
import time

from . import protocol as p
from .transport import Transport

KELVIN = 273.15


class SimHeat3(Transport):
    def __init__(self, standby: float = 200.0, target: float = 1100.0, ramp_per_s: float = 30.0,
                 hold_s: float = 25.0, echo_index: bool = False, device: int = p.DEVICE_ADDR,
                 warnings: tuple[int, ...] = (), errors: tuple[int, ...] = (),
                 name: str = "SIM", clock=time.monotonic, remote: bool = True,
                 setpoint_readonly: bool = False):
        self.standby, self.target = standby, target
        self.ramp, self.hold_s = ramp_per_s, hold_s
        self.echo_index, self.device = echo_index, device
        self.warnings, self.errors = list(warnings), list(errors)
        self.label = "시뮬레이터"
        self.name = name
        self.clock = clock
        self.t0 = self.last = clock()
        self.sp = self.pv = standby
        self.silent = False                      # True 면 응답하지 않음(끊김 시험용)
        self.sent: list[bytes] = []              # 받은 요청 기록(테스트용)
        self.remote = remote                     # 앞면 Remote Control on/off
        self.setpoint_readonly = setpoint_readonly   # True 면 0x411B 쓰기를 0x95 로 거부
        self.hosts: dict[str, int] = {}          # 고유 ID → 호스트 번호
        self.master: int | None = None
        self.selected: int | None = None         # 앞면 Host Address 에서 고른 번호 (None = 아무나)
        self.operate, self.run = True, True
        self.manual_sp: float | None = None      # 쓰기로 받은 설정 온도 [℃]

    # ---- 상태 갱신 ----
    def _advance(self) -> None:
        now = self.clock()
        dt, self.last = now - self.last, now
        up = (self.target - self.standby) / max(self.ramp, 1e-6)   # 램프 0(시험용)이어도 멈추지 않게
        period = 4.0 + up + self.hold_s + up + 10.0
        ph = (now - self.t0) % period
        if ph < 4.0:
            goal = self.standby
        elif ph < 4.0 + up + self.hold_s:
            goal = self.target
        else:
            goal = self.standby
        if self.manual_sp is not None:
            goal = self.manual_sp if self.run else self.sp
        if not self.operate:
            self.pv += (20.0 - self.pv) * (1.0 - math.exp(-dt / 30.0))
            return
        step = self.ramp * dt
        self.sp += max(-step, min(step, goal - self.sp))
        self.pv += (self.sp - self.pv) * (1.0 - math.exp(-dt / 3.0))

    def _electrical(self) -> tuple[float, float]:
        """(Ic [A], Uc [V])."""
        if not self.operate:
            return 0.0, 0.0
        power = 300.0 * (self.pv / 1200.0) ** 2 + 4.0 * max(self.sp - self.pv, 0.0)
        power = max(0.0, min(power, 400.0))
        ohm = 1.2 + 0.002 * self.pv
        ic = math.sqrt(power / ohm)
        return ic, ic * ohm

    # ---- 프레임 응답 ----
    def exchange(self, request: bytes, match=None) -> bytes:
        self.sent.append(request)
        if self.silent:
            raise TimeoutError("응답 없음")
        dev, host, order, data = p.split_frame(request)
        if dev != self.device:
            raise TimeoutError("응답 없음")
        self._advance()
        if order == p.HOST_ASSIGN:
            uid = data.decode("ascii", "replace")
            n = self.hosts.setdefault(uid, len(self.hosts) + 1)
            return p.build_response(order, bytes([n]), self.device, host)
        if order & p.WRITE_BIT:
            code = self._write(order & ~p.WRITE_BIT & 0xFFFF, host, data)
            body = bytes([code]) if order & ~p.WRITE_BIT & 0xFFFF == p.MASTER else bytes([data[0] if data else 1, code])
            return p.build_response(order, body, self.device, host)
        index = data[0] if data else 0
        body = self._answer(order, index, host)
        if self.echo_index and body[-1:] != b"\x99":
            body = bytes([index]) + body
        return p.build_response(order, body, self.device, host)

    def _write(self, order: int, host: int, data: bytes) -> int:
        """쓰기 처리. 돌려주는 값 = 응답 마지막 바이트(0 = 받아들임)."""
        if not self.remote:
            return 0x98
        if order == p.MASTER:
            if host not in self.hosts.values():
                return 0x96
            if self.selected is not None and host != self.selected:
                return 0x98                      # 실장비 12/10: 앞면에서 안 고른 호스트는 '로컬'로 거절
            if data[-1:] == b"\x01":
                if self.master not in (None, host):
                    return 0x97
                self.master = host
            elif self.master == host:
                self.master = None
            return 0
        if self.master != host:
            return 0x97
        if order == p.SETPOINT_T:
            if self.setpoint_readonly:
                return 0x95
            if len(data) < 9:
                return 0x93
            k = struct.unpack(">d", data[-8:])[0]
            if k > 9999.9:
                return 0x91
            if k < 0:
                return 0x92
            self.manual_sp = k - KELVIN
            return 0
        if order in (p.OPERATE, p.RUN_HOLD):
            if data[-1:] not in (b"\x00", b"\x01"):
                return 0x93
            if order == p.OPERATE:
                self.operate = data[-1] == 1
            else:
                self.run = data[-1] == 1
            return 0
        return 0x95

    def _master_bits(self, host: int) -> int:
        reg = host in self.hosts.values()
        other = self.master not in (None, host)
        bits = (self.master == host) | (self.remote << 2) | (reg << 3) | (other << 4)
        if self.remote and reg and not other and self.selected in (None, host):
            bits |= 2
        return bits

    def _answer(self, order: int, index: int, host: int = p.HOST_ADDR) -> bytes:
        ic, uc = self._electrical()
        doubles = {
            p.PROCESS_VALUE: self.pv + KELVIN, p.SETPOINT_T: self.sp + KELVIN,
            p.IC_ACTUAL: ic, p.UC_ACTUAL: uc, p.IE_ACTUAL: 0.0, p.UE_ACTUAL: 0.0,
            p.RAMP_T: self.ramp * 60.0,
            p.IC_TARGET: ic, p.UC_TARGET: 0.0, p.PID_P_T: 25.0, p.PID_I_T: 118.0, p.PID_D_T: 10.0,
        }
        bytes_ = {p.PV_UNIT: 1, p.OPERATE: int(self.operate), p.RUN_HOLD: int(self.run),
                  p.HEATING_MODE: 0, p.WORK_MODE: 1, p.PV_INPUT: 0, p.RAMP_UNIT_T: 1,
                  p.MASTER: self._master_bits(host)}
        texts = {p.PRODUCT_NUMBER: "SIM-HEAT3-PS", p.SERIAL_NUMBER: "SIM0001",
                 p.DEVICE_VERSION: "sim 1.0", p.DEVICE_NAME: "HEAT3-PS",
                 p.CUSTOMER_NAME: self.name}
        if order in doubles:
            return p.double_bytes(doubles[order])
        if order == p.TC_TEMP:
            if index not in (1, 2):
                return b"\x93"
            return p.double_bytes((self.pv if index == 1 else 21.0) + KELVIN)
        if order in bytes_:
            return bytes([bytes_[order]])
        if order in texts:
            return texts[order].encode("ascii")
        if order == p.DEVICE_STATUS:
            return bytes([len(self.errors), len(self.warnings)])
        if order in (p.ERROR_CODE, p.WARNING_CODE):
            codes = self.errors if order == p.ERROR_CODE else self.warnings
            if not 0 <= index < len(codes):
                return b"\x93"
            return codes[index].to_bytes(4, "big")
        return b"\x99"                           # 지원하지 않는 기능
