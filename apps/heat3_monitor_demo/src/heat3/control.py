"""W2: HEAT3-PS 원격 조정 — 허용한 쓰기 주문 네 가지만 만든다.

매뉴얼 6.2.1·6.4·6.5: 쓰기에는 세 가지가 모두 필요하다.
  1) 장치가 REMOTE CONTROL 모드 (앞면 Communication → Remote Control → on).
     켜져 있는 동안 앞면 터치로는 값을 바꿀 수 없다(보기만 가능).
  2) 호스트 등록 (0x7FF0, 고유 ID) → 장치가 호스트 번호를 준다. 이후 모든 프레임에 그 번호를 쓴다.
     등록된 호스트가 여럿이면 앞면 Communication → Host Address 에서 쓸 호스트를 고른다.
  3) 제어 권한(MASTER) 받기 (0x7FF1 에 1). 10초 넘게 프레임이 없으면 권한을 잃는다.
     놓을 때는 0x7FF1 에 0.

허용하는 쓰기: 설정 온도(0x411B), Operate(0x4101), Run/Hold(0x4102), 제어 권한(0x7FF1).
그 밖의 주문(전류 한계, PID, 운전 방식 등)은 build_write 가 거부한다.
주의: 매뉴얼 표 6.59 는 0x411B 를 '읽기'로 적고 있다. 이 장치가 쓰기를 받는지는 실장비에서 확인해야 한다
(거부되면 0x95 '읽기 전용 항목'이 온다). PID 묶음 0x0901(설정 온도 R/W)은 이 장치가 답하지 않았다(12/9).
"""
from __future__ import annotations
import math
import platform
import re
import uuid

from . import protocol as p
from .client import Heat3Client, KELVIN

WRITABLE = {p.SETPOINT_T: "double", p.OPERATE: "byte", p.RUN_HOLD: "byte", p.MASTER: "byte"}
GLOBAL_ORDERS = {p.MASTER}           # 전역 주문은 index 없이 값만 보낸다(6.2.3)
DEFAULT_MAX_SETPOINT = 1500.0        # ℃, 프로그램 쪽 상한 (--max-setpoint 로 바꿈)
MAX_UNIQUE_ID = 32


class ControlError(Exception):
    """쓰기를 보내지 않았거나 장치가 거부한 경우. 메시지는 화면에 그대로 보여 준다."""


def unique_id() -> str:
    """이 PC 의 고유 ID (호스트 등록용). 같은 PC 면 항상 같은 값."""
    name = re.sub(r"[^0-9A-Za-z_-]", "", platform.node())
    if not name:
        name = f"{uuid.getnode():012X}"
    # W3 도 같은 ID 를 쓴다: 바꾸면 장치에 호스트가 하나 더 등록돼 앞면에서 다시 골라야 한다.
    return ("HEAT3W2-" + name)[:MAX_UNIQUE_ID]


def _frame(order: int, data: bytes, device: int, host: int) -> bytes:
    payload = bytes([len(data), device & 0xFF, host & 0xFF, order >> 8, order & 0xFF]) + data
    return bytes([p.HEADER]) + payload + bytes([p.crc_mod256(payload)])


def build_write(order: int, value, device: int = p.DEVICE_ADDR, host: int = p.HOST_ADDR,
                index: int = 1) -> bytes:
    """쓰기 프레임. order 는 읽기 번호(예: 0x411B)로 주고, 최상위 비트는 여기서 붙인다."""
    if order & p.WRITE_BIT or order not in WRITABLE:
        raise ValueError(f"보낼 수 없는 쓰기 주문: {order:#06x} (허용: 설정 온도·Operate·Run/Hold·제어 권한)")
    if WRITABLE[order] == "double":
        v = float(value)
        if not math.isfinite(v):
            raise ValueError("값이 숫자가 아닙니다")
        body = p.double_bytes(v)
    else:
        if value not in (0, 1, True, False):
            raise ValueError("0 또는 1 만 보낼 수 있습니다")
        body = bytes([int(value)])
    data = body if order in GLOBAL_ORDERS else bytes([index & 0xFF]) + body
    return _frame(order | p.WRITE_BIT, data, device, host)


def build_register(uid: str, device: int = p.DEVICE_ADDR) -> bytes:
    """호스트 등록 요청 (그림 6.4: 호스트 주소 0xFF, 주문 0x7FF0, DATA = 고유 ID)."""
    raw = uid.encode("ascii")
    if not 1 <= len(raw) <= MAX_UNIQUE_ID:
        raise ValueError("고유 ID 길이가 맞지 않습니다")
    return _frame(p.HOST_ASSIGN, raw, device, p.REGISTER_HOST)


def master_bits(byte: int) -> dict:
    """0x7FF1 읽기 값 → 상태 (표 6.31)."""
    return {"master": bool(byte & 1), "can_take": bool(byte & 2), "remote": bool(byte & 4),
            "registered": bool(byte & 8), "other_master": bool(byte & 16)}


# 12/10 실장비: 앞면 Host Address 에 고른 호스트가 아닌 번호로 권한을 요청하면 0x97 이 아니라 0x98(로컬)이 왔고,
# 고른 호스트(1번)의 통신이 10초 넘게 끊기자 "Remote communication is broken. The Device returned to local
# control." 이 뜨며 Remote Control 이 꺼졌다. → 0x98·0x97 은 둘 다 '호스트 선택'까지 안내한다.
SELECT_HOST = ("앞면 Communication → Remote Control 이 on 인지, 그리고 Communication → Host Address 에서 "
               "이 PC(호스트 {host}, ID {uid})가 골라져 있는지 확인하세요. 고른 뒤 Remote Control 을 다시 on 으로 "
               "바꾸고 '제어 권한 받기'를 누르세요.")
REJECT_HINT = {
    0x98: "장치가 이 호스트에게는 로컬 모드라고 답했습니다 — " + SELECT_HOST,
    0x96: "장치에 등록되지 않은 호스트입니다 — '제어 권한 받기'를 다시 누르세요.",
    0x97: "제어 권한이 없습니다 — 다른 호스트가 권한을 갖고 있거나, " + SELECT_HOST,
    0x95: "장치가 이 항목의 쓰기를 받지 않습니다(읽기 전용 항목).",
    0x91: "값이 장치 허용 범위보다 큽니다.", 0x92: "값이 장치 허용 범위보다 작습니다.",
}


class Heat3Controller:
    """Heat3Client 하나에 붙여 쓰는 제어기. 모든 호출은 통신 스레드 한 곳에서만 한다."""

    def __init__(self, client: Heat3Client, max_setpoint: float = DEFAULT_MAX_SETPOINT,
                 uid: str | None = None):
        self.c = client
        self.max_setpoint = float(max_setpoint)
        self.uid = uid or unique_id()
        self.is_master = False
        self.ramp_text = ""

    # ---- 저수준 ----
    def _send(self, frame: bytes, order: int) -> bytes:
        try:
            raw = self.c.t.exchange(frame, lambda r: r[4:6] == frame[4:6])
            return p.parse_response(raw, order, self.c.device)
        except (p.ProtocolError, OSError) as e:
            raise ControlError(f"통신 실패: {e}") from e

    def _write(self, order: int, value) -> None:
        data = self._send(build_write(order, value, self.c.device, self.c.host), order | p.WRITE_BIT)
        code = data[-1] if data else None
        if code != 0:
            if code in (0x96, 0x97, 0x98):      # 장치 쪽에서 권한이 풀림 → 화면도 읽기 전용으로
                self.is_master = False
            why = REJECT_HINT.get(code) or p.REJECT_TEXT.get(code, f"응답 코드 {code}")
            why = why.format(host=self.c.host, uid=self.uid)
            raise ControlError(f"장치가 거부함 ({order:#06x}): {why}")

    def _require_master(self) -> None:
        if not self.is_master:
            raise ControlError("먼저 '제어 권한 받기'를 누르세요.")

    # ---- 권한 ----
    def status(self) -> dict | None:
        """제어 권한 상태. 장치가 빈 응답을 주면(Remote Control 꺼짐 등) None."""
        try:
            data = self.c.query(p.MASTER)
        except (p.ProtocolError, OSError):
            return None
        return master_bits(data[-1]) if data else None

    def register(self) -> int:
        data = self._send(build_register(self.uid, self.c.device), p.HOST_ASSIGN)
        if not data or data[-1] in (0, p.REGISTER_HOST) or data[-1] in p.REJECT_TEXT:
            raise ControlError(f"호스트 등록 실패 (응답 {data.hex(' ') or '없음'}) — "
                               "앞면 Communication → Remote Control 이 on 인지 확인하세요.")
        self.c.host = data[-1]
        return self.c.host

    def take_control(self) -> str:
        host = self.register()
        st = self.status()
        if st and st["other_master"] and not st["master"]:
            raise ControlError("다른 호스트가 제어 권한을 갖고 있습니다. 그쪽 프로그램을 닫거나 "
                               "60초 넘게 통신이 끊기면 받을 수 있습니다.")
        if st and st["remote"] and st["registered"] and not st["can_take"] and not st["master"]:
            raise ControlError("이 PC 는 등록됐지만 앞면에서 골라진 호스트가 아닙니다 — "
                               + SELECT_HOST.format(host=host, uid=self.uid))
        self._write(p.MASTER, 1)
        self.is_master = True
        self.ramp_text = self.read_ramp_text()
        return f"제어 권한을 받았습니다 (호스트 {host}, ID {self.uid}). 램프 {self.ramp_text}"

    def release(self) -> str:
        if not self.is_master:
            return "제어 권한이 없습니다(이미 놓음)."
        self.is_master = False          # 보내기가 실패해도 프로그램은 쓰기를 멈춘다
        self._write(p.MASTER, 0)
        return "제어 권한을 놓았습니다. 앞면에서 Remote Control 을 off 로 돌리면 터치 조작이 풀립니다."

    # ---- 값 ----
    def read_ramp(self) -> tuple[float, str]:
        rate = self.c._double(p.RAMP_T)
        unit = p.RAMP_UNITS.get(self.c._byte(p.RAMP_UNIT_T), "?")
        return rate, unit

    def read_ramp_text(self) -> str:
        try:
            rate, unit = self.read_ramp()
        except (p.ProtocolError, OSError):
            return "읽기 실패"
        return f"{rate:g} {unit}" if rate > 0 else "0 (꺼짐)"

    def check_setpoint(self, celsius: float) -> float:
        """보내기 전 검사(통신 없음). 문제가 있으면 ControlError."""
        try:
            v = float(celsius)
        except (TypeError, ValueError):
            raise ControlError("설정 온도는 숫자로 적으세요.") from None
        if not math.isfinite(v):
            raise ControlError("설정 온도는 숫자로 적으세요.")
        if v < 0.0:
            raise ControlError("설정 온도는 0 ℃ 이상이어야 합니다.")
        if v > self.max_setpoint:
            raise ControlError(f"프로그램 상한 {self.max_setpoint:g} ℃ 를 넘습니다 "
                               "(바꾸려면 --max-setpoint).")
        return v

    def set_setpoint(self, celsius: float) -> str:
        v = self.check_setpoint(celsius)
        self._require_master()
        try:
            rate, unit = self.read_ramp()
        except (p.ProtocolError, OSError) as e:
            raise ControlError(f"램프 값을 읽지 못해 보내지 않았습니다: {e}") from e
        if not rate > 0:
            raise ControlError("장치 램프가 0(꺼짐)이라 설정 온도가 한 번에 바뀝니다. "
                               "앞면에서 램프를 먼저 설정하세요. 보내지 않았습니다.")
        self._write(p.SETPOINT_T, v + KELVIN if self.c.wire_kelvin else v)
        return f"설정 온도 {v:g} ℃ 를 보냈습니다 (램프 {rate:g} {unit})."

    def set_operate(self, on: bool) -> str:
        self._require_master()
        self._write(p.OPERATE, 1 if on else 0)
        return "Operate 켜짐 — 가열을 시작합니다." if on else "Operate 꺼짐 — 출력을 멈췄습니다."

    def set_run(self, run: bool) -> str:
        self._require_master()
        self._write(p.RUN_HOLD, 1 if run else 0)
        return "Run — 램프를 이어 갑니다." if run else "Hold — 지금 설정 온도에서 멈춥니다."
