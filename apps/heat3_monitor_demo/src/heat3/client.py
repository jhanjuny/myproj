"""HEAT3-PS 한 대를 읽는 클라이언트. 읽기 전용 (쓰기는 W2 의 control.Heat3Controller).

read() 는 통신이 실패해도 예외를 내지 않고 ok=False 인 사전을 돌려준다
(연속 감시 중 한 번의 시간 초과로 프로그램이 죽지 않게 — TMC13 모니터와 같은 방침).

온도는 통신에서 켈빈으로 온다(매뉴얼 표 6.59·6.90). 화면·기록은 ℃ 로 바꿔 쓴다.
장치가 켈빈이 아닌 값으로 답하는 것이 실물에서 확인되면 wire_kelvin=False 로 끈다.
"""
from __future__ import annotations
import math

from . import protocol as p
from .transport import Transport

NAN = float("nan")
KELVIN = 273.15
FIELDS = ("pv", "sp", "ic", "uc", "power", "ic_target", "uc_target", "pid_p", "pid_i", "pid_d")
MAX_CODES = 4           # 한 주기에 읽어 오는 오류·경고 코드 수(각각)


class Heat3Client:
    def __init__(self, transport: Transport, name: str = "HEAT3",
                 device: int = p.DEVICE_ADDR, wire_kelvin: bool = True):
        self.t = transport
        self.name = name
        self.device = device
        self.host = p.HOST_ADDR          # 호스트 등록(W2 제어) 뒤에는 장치가 준 번호로 바뀜
        self.wire_kelvin = wire_kelvin
        self.info: dict[str, str] = {}

    # ---- 저수준 ----
    def query(self, order: int, index: int = 1) -> bytes:
        req = p.build_read(order, index, self.device, self.host)
        raw = self.t.exchange(req, lambda r: r[4:6] == req[4:6])   # 다른 주문의 늦은 응답은 건너뜀
        return p.parse_response(raw, order, self.device)

    def _double(self, order: int, index: int = 1) -> float:
        return p.as_double(order, self.query(order, index))

    def _byte(self, order: int, index: int = 1) -> int:
        return p.as_byte(order, self.query(order, index))

    def _temp(self, kelvin: float) -> float:
        return kelvin - KELVIN if self.wire_kelvin else kelvin

    # ---- 값 읽기 ----
    def read(self) -> dict:
        out = {k: NAN for k in FIELDS}
        out.update(name=self.name, pv_unit="℃", operate=None, run=None, mode="", heating="",
                   errors=[], warnings=[], ok=False, error="")
        try:
            unit = self._byte(p.PV_UNIT)
            pv = self._double(p.PROCESS_VALUE)
            if unit == 3:                               # PV 가 전압(아날로그 입력)인 설정
                out["pv"], out["pv_unit"] = pv, "V"
            else:
                out["pv"] = self._temp(pv)
            out["sp"] = self._temp(self._double(p.SETPOINT_T))
            out["ic"] = self._double(p.IC_ACTUAL)
            out["uc"] = self._double(p.UC_ACTUAL)
            out["power"] = out["ic"] * out["uc"]
            out["ic_target"] = self._double(p.IC_TARGET)
            out["uc_target"] = self._double(p.UC_TARGET)
            out["pid_p"] = self._double(p.PID_P_T)
            out["pid_i"] = self._double(p.PID_I_T)
            out["pid_d"] = self._double(p.PID_D_T)
            out["operate"] = bool(self._byte(p.OPERATE))
            out["run"] = bool(self._byte(p.RUN_HOLD))
            out["mode"] = p.WORK_MODES.get(self._byte(p.WORK_MODE), "?")
            out["heating"] = p.HEATING_MODES.get(self._byte(p.HEATING_MODE), "?")
            n_err, n_warn = p.as_pair(p.DEVICE_STATUS, self.query(p.DEVICE_STATUS))
            out["errors"] = self._codes(p.ERROR_CODE, n_err)
            out["warnings"] = self._codes(p.WARNING_CODE, n_warn)
            out["ok"] = True
        except (p.ProtocolError, OSError) as e:
            out["error"] = str(e) or type(e).__name__
        return out

    def _codes(self, order: int, count: int) -> list[int]:
        codes = []
        for i in range(min(count, MAX_CODES)):
            for index in (i, i + 1):        # index 가 0부터인지 1부터인지 매뉴얼에 없어 둘 다 시도
                try:
                    code = p.as_code(order, self.query(order, index))
                except p.ProtocolError:
                    continue
                if code and code not in codes:
                    codes.append(code)
                    break
        return codes

    # ---- 첫 연결 점검용 ----
    def probe(self) -> list[str]:
        """주문마다 받은 그대로(16진)와 해석한 값을 보여 준다. 앞면 표시와 눈으로 대조하는 용도."""
        lines = [f"[{self.name}] {self.t.label}  장치 주소 {self.device:#04x}"]

        def show(label, order, index=1, kind="double"):
            try:
                data = self.query(order, index)
            except (p.ProtocolError, OSError) as e:
                lines.append(f"  {label:<22} {order:#06x}/{index}: 읽기 실패 — {e}")
                return
            try:
                if kind == "text":
                    val = repr(p.as_text(data))
                elif kind == "byte":
                    val = str(p.as_byte(order, data))
                elif kind == "pair":
                    val = "오류 {}개, 경고 {}개".format(*p.as_pair(order, data))
                elif kind == "master":
                    if not data:
                        val = "빈 응답 (Remote Control 꺼짐 또는 이 호스트 미등록)"
                    else:
                        b = data[-1]
                        val = (f"{b:#04x}: 권한 {'있음' if b & 1 else '없음'}, 받기 "
                               f"{'가능' if b & 2 else '불가'}, Remote Control {'on' if b & 4 else 'off'}, "
                               f"등록 {'됨' if b & 8 else '안 됨'}, 다른 호스트 권한 {'있음' if b & 16 else '없음'}")
                elif kind == "ramp_unit":
                    val = p.RAMP_UNITS.get(p.as_byte(order, data), "?")
                elif kind == "temp":
                    k = p.as_double(order, data)
                    val = f"{k:.3f}  (켈빈이면 {k - KELVIN:.2f} ℃)" if math.isfinite(k) else str(k)
                else:
                    val = f"{p.as_double(order, data):.4f}"
            except p.ProtocolError as e:
                val = f"해석 실패 — {e}"
            lines.append(f"  {label:<22} {order:#06x}/{index}: [{data.hex(' ')}]  → {val}")

        for label, order in (("제품 번호", p.PRODUCT_NUMBER), ("일련 번호", p.SERIAL_NUMBER),
                             ("장치 버전", p.DEVICE_VERSION), ("장치 이름", p.DEVICE_NAME),
                             ("사용자 지정 이름", p.CUSTOMER_NAME)):
            show(label, order, kind="text")
        show("PV 단위(0K 1℃ 2℉ 3V)", p.PV_UNIT, kind="byte")
        show("PV 입력 선택", p.PV_INPUT, kind="byte")
        show("PV (앞면 큰 숫자)", p.PROCESS_VALUE, kind="temp")
        show("설정 온도", p.SETPOINT_T, kind="temp")
        show("열전대 1", p.TC_TEMP, 1, kind="temp")
        show("열전대 2", p.TC_TEMP, 2, kind="temp")
        show("Ic 전류 [A]", p.IC_ACTUAL)
        show("Uc 전압 [V]", p.UC_ACTUAL)
        show("Ie 방출 전류 [A]", p.IE_ACTUAL)
        show("Ue 방출 전압 [V]", p.UE_ACTUAL)
        show("Operate(0 꺼짐 1 켜짐)", p.OPERATE, kind="byte")
        show("Run/Hold(0 Hold 1 Run)", p.RUN_HOLD, kind="byte")
        show("가열 방식(0 RES 1 EB)", p.HEATING_MODE, kind="byte")
        show("운전 방식(0 수동 1 PID)", p.WORK_MODE, kind="byte")
        show("장치 상태", p.DEVICE_STATUS, kind="pair")
        show("램프 (설정 온도 변화 속도)", p.RAMP_T)
        show("램프 단위", p.RAMP_UNIT_T, kind="ramp_unit")
        show("Ic 목표 [A]", p.IC_TARGET)
        show("Uc 목표 [V]", p.UC_TARGET)
        show("PID P (T 모드)", p.PID_P_T)
        show("PID I (T 모드)", p.PID_I_T)
        show("PID D (T 모드)", p.PID_D_T)
        show("제어 권한 상태 (W2/W3)", p.MASTER, kind="master")
        return lines
