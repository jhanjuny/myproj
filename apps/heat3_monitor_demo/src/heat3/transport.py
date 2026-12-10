"""전송 계층 — TCP(랜선, TMC13 과 같은 방식) / 시리얼(RS232·RS485).

exchange(request, match) : 요청을 보내고 응답 프레임 하나를 돌려준다(match 가 있으면 맞는 것만).
  요청은 반드시 하나씩 보내고 답을 받은 뒤 다음을 보낸다 — 실장비는 한꺼번에 보낸 요청 중
  첫 번째에만 바로 답하고 나머지 답을 다음 요청 때 내놓는다(2026-12-09 확인).
  헤더 0xBB 를 찾고 → 길이 바이트 L → (5 + L) 바이트를 더 읽으면 한 프레임.
응답이 없으면 TimeoutError(OSError 의 하위). TCP 는 시간 초과·끊김 모두 연결을 닫고
다음 호출 때 스스로 다시 연다(장치 쪽에 밀린 답을 버리기 위해).
"""
from __future__ import annotations
import socket

from . import protocol as p


class Transport:
    label = ""

    def exchange(self, request: bytes, match=None) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        pass

    @staticmethod
    def _collect(read) -> bytes:
        """read(n) 은 최대 n 바이트를 돌려준다(시간 초과면 모자라게)."""
        for _ in range(64):                      # 헤더가 나올 때까지 찌꺼기 버림
            b = read(1)
            if not b:
                raise TimeoutError("응답 없음")
            if b[0] == p.HEADER:
                break
        else:
            raise TimeoutError("응답에서 프레임 머리를 찾지 못함")
        length = read(1)
        if not length:
            raise TimeoutError("응답이 중간에 끊김")
        need = p.frame_rest_length(length[0])
        rest = read(need)
        if len(rest) < need:
            raise TimeoutError(f"응답이 중간에 끊김 ({2 + len(rest)}/{2 + need} 바이트)")
        return b + length + rest

    @classmethod
    def _collect_matching(cls, read, match) -> bytes:
        """match(frame) 가 참인 프레임이 나올 때까지 읽는다. 늦게 도착한 이전 응답은 버린다."""
        for _ in range(8):
            raw = cls._collect(read)
            if match is None or match(raw):
                return raw
        raise TimeoutError("보낸 주문에 맞는 응답이 오지 않음")


class TcpTransport(Transport):
    """HEAT3-PS 뒷면 ETH 포트. 장치 메뉴의 'TCP server port' 로 접속한다."""

    def __init__(self, host: str, port: int, timeout: float = 1.5):
        self.addr, self.timeout = (host, port), timeout
        self.label = f"{host}:{port}"
        self.sock = None
        self._open()            # 처음 접속에 실패하면 바로 알린다

    def _open(self) -> None:
        self.sock = socket.create_connection(self.addr, timeout=self.timeout)

    def _read(self, n: int) -> bytes:
        buf = b""
        try:
            while len(buf) < n:
                chunk = self.sock.recv(n - len(buf))
                if not chunk:
                    raise ConnectionError("장치가 연결을 닫음")
                buf += chunk
        except socket.timeout:
            pass
        return buf

    def exchange(self, request: bytes, match=None) -> bytes:
        try:
            if self.sock is None:           # 이전에 끊겼으면 다시 접속
                self._open()
            self.sock.settimeout(0.0)       # 이전 주기의 찌꺼기 버림
            try:
                while True:
                    if not self.sock.recv(256):
                        raise ConnectionError("장치가 연결을 닫음")
            except BlockingIOError:
                pass
            self.sock.settimeout(self.timeout)
            self.sock.sendall(request)
            return self._collect_matching(self._read, match)
        except OSError:
            # 시간 초과·어긋난 답 포함. 장치는 연결 안에 밀린 답을 쌓아 두고 요청 하나에 하나씩만
            # 내놓아서, 한 번 어긋나면 같은 연결에서는 계속 어긋난다. 다시 접속하면 풀린다(2026-12-09 확인).
            self.close()
            raise

    def close(self) -> None:
        try:
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass
        self.sock = None


class SerialTransport(Transport):
    """HEAT3-PS 뒷면 D-sub 9핀(RS232 또는 RS485). 8비트·패리티 없음·정지 1비트 고정."""

    def __init__(self, port: str, baud: int = 57600, timeout: float = 1.0):
        self._cfg = (port, baud, timeout)
        self.label = f"{port} {baud}bps"
        self.ser = None
        self._open()

    def _open(self) -> None:
        import serial  # pyserial (랜선·시뮬레이터만 쓸 때는 없어도 됨)
        port, baud, timeout = self._cfg
        self.ser = serial.Serial(port, baudrate=baud, bytesize=serial.EIGHTBITS,
                                 parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                                 timeout=timeout)

    def exchange(self, request: bytes, match=None) -> bytes:
        try:
            if self.ser is None:            # USB 를 뺐다 꽂은 뒤 등
                self._open()
            self.ser.reset_input_buffer()
            self.ser.write(request)
            return self._collect_matching(self.ser.read, match)
        except TimeoutError:
            raise
        except OSError:
            self.close()
            raise

    def close(self) -> None:
        try:
            if self.ser is not None:
                self.ser.close()
        except Exception:  # noqa: BLE001
            pass
        self.ser = None
