"""CLI·GUI 공통: 연결 옵션 → 장치 클라이언트 목록.

장치 목록(--devices) 문법, 쉼표로 여러 대:
  tcp    : "HT=10.10.80.63:1025"   (포트를 빼면 --tcp-port)
  serial : "HT=COM7"               (RS232 는 한 포트에 한 대)
  sim    : "HT,LT"                 (이름만)
"""
from __future__ import annotations
import argparse

from . import protocol as p
from .client import Heat3Client

DEFAULT_TCP_PORT = 1025      # TMC13 이 쓰는 값. HEAT3 는 장치 메뉴의 'TCP server port' 를 확인할 것.
DEFAULT_BAUD = 57600         # 매뉴얼 표 6.1 기본값


def add_connection_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--backend", choices=["sim", "tcp", "serial"],
                    help="sim=가상 장치 / tcp=랜선(ETH 포트) / serial=COM 포트(RS232·RS485)")
    ap.add_argument("--devices", default=None,
                    help='장치 목록. tcp: "HT=10.10.80.63:1025"  serial: "HT=COM7"  sim: "HT,LT"')
    ap.add_argument("--tcp-port", type=int, default=DEFAULT_TCP_PORT,
                    help=f"tcp: 목록에 포트를 안 적었을 때 쓰는 값 (기본 {DEFAULT_TCP_PORT})")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="serial: 통신 속도 (장치 기본 57600)")
    ap.add_argument("--addr", type=lambda s: int(s, 0), default=p.DEVICE_ADDR,
                    help="장치 주소 (기본 0xC8)")
    ap.add_argument("--timeout", type=float, default=1.5, help="응답을 기다리는 시간[초]")
    ap.add_argument("--wire-unit", choices=["kelvin", "asis"], default="kelvin",
                    help="통신 온도 단위. kelvin=켈빈으로 받아 ℃ 로 바꿈(매뉴얼) / asis=받은 값 그대로")


def parse_devices(text: str | None, backend: str) -> list[tuple[str, str]]:
    """→ [(이름, 대상)]. 대상은 tcp 'host:port', serial 'COMn', sim ''."""
    if not text:
        if backend == "sim":
            return [("HEAT3", "")]
        raise ValueError('--devices 가 필요합니다 (예: "HT=10.10.80.63:1025")')
    out = []
    for i, part in enumerate(s.strip() for s in text.split(",") if s.strip()):
        name, sep, target = part.partition("=")
        if backend == "sim":
            name, target = part, ""
        elif not sep:                            # 이름 없이 주소만 적은 경우
            name, target = (f"HEAT3-{i + 1}" if i else "HEAT3"), part
        if not name.strip() or (backend != "sim" and not target.strip()):
            raise ValueError(f"장치 항목을 읽을 수 없음: {part!r}")
        out.append((name.strip(), target.strip()))
    if len({n for n, _ in out}) != len(out):
        raise ValueError("장치 이름이 겹칩니다")
    return out


def _split_host(target: str, default_port: int) -> tuple[str, int]:
    host, sep, port = target.rpartition(":")
    if not sep:
        return target, default_port
    if not port.isdigit():
        raise ValueError(f"포트는 숫자: {target!r}")
    return host, int(port)


def make_clients(args) -> list[Heat3Client]:
    kelvin = getattr(args, "wire_unit", "kelvin") == "kelvin"
    clients = []
    try:
        for name, target in parse_devices(args.devices, args.backend):
            if args.backend == "sim":
                from .simulator import SimHeat3
                n = len(clients)                 # 여러 대면 조건을 조금씩 다르게
                t = SimHeat3(standby=200.0 - 50.0 * n, target=1100.0 - 650.0 * n,
                             ramp_per_s=30.0 / (1 + 2 * n), name=name)
            elif args.backend == "tcp":
                from .transport import TcpTransport
                t = TcpTransport(*_split_host(target, args.tcp_port), timeout=getattr(args, "timeout", 1.5))
            else:
                from .transport import SerialTransport
                t = SerialTransport(target, args.baud, timeout=getattr(args, "timeout", 1.5))
            clients.append(Heat3Client(t, name, args.addr, kelvin))
    except Exception:
        for c in clients:
            c.t.close()
        raise
    return clients


def describe(args) -> str:
    if args.backend == "sim":
        return "시뮬레이터 (가상 HEAT3-PS)"
    devs = parse_devices(args.devices, args.backend)
    shown = ", ".join(t if args.backend == "serial" else "{}:{}".format(*_split_host(t, args.tcp_port))
                      for _n, t in devs)
    return f"HEAT3-PS · {shown}" + (f" {args.baud}bps" if args.backend == "serial" else "")
