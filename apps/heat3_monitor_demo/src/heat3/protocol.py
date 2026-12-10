"""Prevac 직렬 프로토콜 프레임 — 읽기 주문만 (쓰기는 W2 의 control.py 가 따로 만든다).

출처: HEAT3-PS User manual rev. 2, 6장 REMOTE CONTROL (6.2 DATA FRAME, 6.9 ORDERS LIST).
TMC13(QCM)과 같은 프레임이다:

  BB | DATA_LEN | DEVICE_ADDR | HOST_ADDR | FUNC_MSB | FUNC_LSB | DATA[DATA_LEN] | CRC
  - DEVICE_ADDR 기본 0xC8, HOST_ADDR 0x01 (읽기는 등록 없이 항상 허용 — 6.2.1)
  - FUNC 최상위 비트: 0 = 읽기, 1 = 쓰기.  이 모듈은 1 인 주문을 만들지 않는다.
  - CRC = 헤더(BB)를 뺀 나머지 바이트 합 mod 256
  - Double = 8바이트 IEEE754 빅엔디안

읽기 요청은 항상 DATA = index 1바이트로 보낸다('index 무관' 주문도 1을 넣으라고 매뉴얼이 요구).
응답의 DATA 는 [index]+값 일 수도, 값만 일 수도 있다(매뉴얼 예시는 앞쪽, TMC13 실장비는 뒤쪽).
그래서 값은 항상 DATA 의 '끝에서부터' 꺼낸다.
"""
from __future__ import annotations
import struct

HEADER = 0xBB
DEVICE_ADDR = 0xC8
HOST_ADDR = 0x01
WRITE_BIT = 0x8000

# ---- HEAT3 주문 (6.9.2, 함수코드 0x41..) ----
OPERATE = 0x4101          # 0 = Operate OFF, 1 = ON
RUN_HOLD = 0x4102         # 0 = HOLD, 1 = RUN
PV_UNIT = 0x4103          # 0 K, 1 ℃, 2 ℉, 3 V
TC_TEMP = 0x4104          # index 1·2 = 열전대 채널, Double [K]
HEATING_MODE = 0x410B     # 0 = RES(저항 가열), 1 = EB(전자빔)
WORK_MODE = 0x410C        # 0 수동, 1 PID 자동, 2 외부 제어, 3 PID Out
PV_INPUT = 0x410E         # PV 로 쓰는 입력 (0 Tc1, 1 Tc2, 2 D1, 3 D2, 4 RTD, 5 Ain1, 6 Ain2)
SETPOINT_T = 0x411B       # Double [K]
RAMP_T = 0x411C           # Double  설정 온도가 변하는 속도 (단위는 RAMP_UNIT_T)
RAMP_UNIT_T = 0x411D      # 0 = /s, 1 = /min, 2 = /h
UC_ACTUAL = 0x412F        # Double [V]  히터(캐소드) 전압
UE_ACTUAL = 0x4131        # Double [V]  EB 방출 전압
IC_ACTUAL = 0x4133        # Double [A]  히터(캐소드) 전류
IE_ACTUAL = 0x4134        # Double [A]  EB 방출 전류
PROCESS_VALUE = 0x413A    # Double [K 또는 V]  앞면 큰 숫자
PID_P_T = 0x4121          # Double  T 모드 PID 의 P (12/10 실장비 25)
PID_I_T = 0x4122          # Double  T 모드 PID 의 I (12/10 실장비 118)
PID_D_T = 0x4123          # Double  T 모드 PID 의 D (12/10 실장비 10)
UC_TARGET = 0x412E        # Double [V]  Uc 목표값
IC_TARGET = 0x4132        # Double [A]  Ic 목표값 (RES·PID 자동이면 PID 가 정하는 전류)
# PID 출력 0x0911 은 이 장치가 답하지 않는다(12/9·12/10) — 읽지 않는다(시간 초과로 주기가 밀림).

# ---- 전역 주문 (6.9.1, 함수코드 0x7F..) ----
PRODUCT_NUMBER = 0x7F01   # ASCII
SERIAL_NUMBER = 0x7F02    # ASCII
DEVICE_VERSION = 0x7F03   # ASCII
DEVICE_NAME = 0x7F05      # ASCII
CUSTOMER_NAME = 0x7F06    # ASCII (화면 위쪽에 뜨는 이름)
DEVICE_STATUS = 0x7F50    # 2바이트: 오류 개수, 경고 개수
ERROR_CODE = 0x7F51       # index = 몇 번째 오류 → 코드 4바이트
WARNING_CODE = 0x7F52     # index = 몇 번째 경고 → 코드 4바이트
HOST_ASSIGN = 0x7FF0      # 호스트 등록: 고유 ID(ASCII)를 보내면 호스트 번호를 받음 (6.4.4)
MASTER = 0x7FF1           # 읽기 = 제어 권한 상태 비트, 쓰기 1/0 = 권한 받기/놓기 (표 6.31)
REGISTER_HOST = 0xFF      # 등록 요청 프레임의 호스트 주소 (그림 6.4)

PV_UNITS = {0: "K", 1: "℃", 2: "℉", 3: "V"}
WORK_MODES = {0: "수동", 1: "PID 자동", 2: "외부 제어", 3: "PID Out"}
HEATING_MODES = {0: "RES", 1: "EB"}
RAMP_UNITS = {0: "℃/s", 1: "℃/min", 2: "℃/h"}

# 6.6·6.8 상태 코드
STATUS_TEXT = {
    0x7F01: "내부 통신 오류", 0x7F02: "Anybus 모듈 통신 오류",
    0x7F03: "Bluetooth 모듈 통신 오류", 0x7F04: "디스크 공간 매우 부족",
    0x7F80: "디스크 공간 부족", 0x7F06: "내부 온도 읽기 실패",
    0x7F07: "내부 온도가 안전 수준 초과", 0x7F08: "내부 온도 과열 — 대기로 전환",
    0x4101: "DC 모듈 없음", 0x4102: "버스 연결 끊김", 0x4103: "DC 전원 고장 또는 단락",
    0x4104: "HV 전원 고장", 0x4105: "HV 전원 단락", 0x4106: "주 전원 이상",
    0x4107: "안전 릴레이 고장",
    0x4180: "DC 부하 없음 또는 연결 끊김", 0x4181: "DC 전류가 한계에 도달",
    0x4182: "방출 전류가 한계에 도달", 0x4183: "외부 인터락 없음", 0x4184: "진공 인터락 없음",
}

# 6.7 주문이 거부될 때 DATA 마지막 바이트에 오는 코드
REJECT_TEXT = {
    0x91: "값이 너무 큼", 0x92: "값이 너무 작음", 0x93: "잘못된 인자(형식 또는 index 범위)",
    0x95: "읽기 전용 항목", 0x96: "등록되지 않은 호스트", 0x97: "제어 권한이 없는 호스트",
    0x98: "장치가 로컬 모드", 0x99: "지원하지 않는 기능",
}


class ProtocolError(Exception):
    pass


def crc_mod256(payload: bytes) -> int:
    return sum(payload) & 0xFF


def build_read(order: int, index: int = 1, device: int = DEVICE_ADDR, host: int = HOST_ADDR) -> bytes:
    """읽기 요청 프레임. 쓰기 주문(최상위 비트 1)은 만들지 않는다."""
    if not 0 <= order <= 0xFFFF or order & WRITE_BIT:
        raise ValueError(f"읽기 전용: 주문 {order:#06x} 는 보낼 수 없습니다")
    payload = bytes([1, device & 0xFF, host & 0xFF, order >> 8, order & 0xFF, index & 0xFF])
    return bytes([HEADER]) + payload + bytes([crc_mod256(payload)])


def frame_rest_length(length_byte: int) -> int:
    """헤더·길이 2바이트 뒤에 더 읽어야 할 바이트 수."""
    return 5 + length_byte


def split_frame(raw: bytes) -> tuple[int, int, int, bytes]:
    """프레임 → (장치 주소, 호스트 주소, 주문, DATA). 길이·CRC 를 검사한다."""
    if len(raw) < 7 or raw[0] != HEADER:
        raise ProtocolError(f"프레임 머리가 아님: {raw.hex(' ')}")
    total = 7 + raw[1]
    if len(raw) != total:
        raise ProtocolError(f"프레임 길이 불일치: 기대 {total}, 실제 {len(raw)}")
    if crc_mod256(raw[1:-1]) != raw[-1]:
        raise ProtocolError(f"CRC 불일치: {raw.hex(' ')}")
    return raw[2], raw[3], (raw[4] << 8) | raw[5], raw[6:-1]


def parse_response(raw: bytes, order: int, device: int = DEVICE_ADDR) -> bytes:
    """응답 프레임이 보낸 주문에 대한 것인지 확인하고 DATA 를 돌려준다."""
    dev, _host, got, data = split_frame(raw)
    if dev != device:
        raise ProtocolError(f"다른 장치의 응답: 주소 {dev:#04x} (기대 {device:#04x})")
    if got != order:
        raise ProtocolError(f"다른 주문의 응답: {got:#06x} (기대 {order:#06x})")
    return data


def _rejected(order: int, data: bytes) -> ProtocolError:
    code = data[-1] if data else None
    why = REJECT_TEXT.get(code, "응답이 짧음")
    return ProtocolError(f"주문 {order:#06x} 거부/형식 다름: {why} (DATA {data.hex(' ') or '없음'})")


def as_double(order: int, data: bytes) -> float:
    if len(data) < 8:
        raise _rejected(order, data)
    return struct.unpack(">d", data[-8:])[0]


def as_byte(order: int, data: bytes) -> int:
    if not data or data[-1] in REJECT_TEXT:
        raise _rejected(order, data)
    return data[-1]


def as_pair(order: int, data: bytes) -> tuple[int, int]:
    """0x7F50: (오류 개수, 경고 개수)."""
    if len(data) < 2:
        raise _rejected(order, data)
    return data[-2], data[-1]


def as_code(order: int, data: bytes) -> int:
    """0x7F51/52: 상태 코드(끝 4바이트, 빅엔디안)."""
    if len(data) < 4:
        raise _rejected(order, data)
    return int.from_bytes(data[-4:], "big")


def as_text(data: bytes) -> str:
    return "".join(chr(b) for b in data if 32 <= b < 127).strip()


def status_text(code: int) -> str:
    return f"{code:04X} {STATUS_TEXT.get(code, '알 수 없는 코드')}"


# ---- 시뮬레이터·테스트용 ----
def build_response(order: int, data: bytes, device: int = DEVICE_ADDR, host: int = HOST_ADDR) -> bytes:
    if len(data) > 0xFF:
        raise ValueError("DATA 가 너무 김")
    payload = bytes([len(data), device, host, order >> 8, order & 0xFF]) + data
    return bytes([HEADER]) + payload + bytes([crc_mod256(payload)])


def double_bytes(value: float) -> bytes:
    return struct.pack(">d", value)
