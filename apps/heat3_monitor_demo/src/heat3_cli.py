"""HEAT3-PS 모니터 (데모) — 명령줄, 읽기 전용.

사용:
  python src/heat3_cli.py                                                # 시뮬레이터로 감시
  python src/heat3_cli.py --backend tcp --devices "HT=10.10.80.63:1025"  # 실장비(랜선)
  python src/heat3_cli.py --backend tcp --devices "HT=10.10.80.63:1025" --probe   # 받은 값 그대로(앞면과 대조)
  python src/heat3_cli.py --backend serial --devices "HT=COM7"           # 실장비(RS232)
  python src/heat3_cli.py --count 10 --log-dir logs                      # 10번 읽고 종료, CSV 기록
"""
from __future__ import annotations
import argparse
import datetime as dt
import sys
import time

from heat3 import connect
from heat3 import protocol as p
from heat3.csv_logger import HourlyCsvLogger


def _state(d: dict) -> str:
    if not d["ok"]:
        return "통신 오류: " + d["error"]
    parts = ["가열 중" if d["operate"] else "대기", d["heating"], d["mode"]]
    parts += ["오류 " + p.status_text(c) for c in d["errors"]]
    parts += ["경고 " + p.status_text(c) for c in d["warnings"]]
    return " · ".join(parts)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):      # 원격 ssh·리디렉션에서도 한글이 깨지지 않게
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Prevac HEAT3-PS 모니터 데모 (읽기 전용)")
    connect.add_connection_args(ap)
    ap.add_argument("--interval", type=float, default=1.0, help="읽는 간격[초]")
    ap.add_argument("--count", type=int, default=0, help="이 횟수만큼 읽고 종료 (0=계속)")
    ap.add_argument("--log-dir", default=None, help="지정하면 CSV 로 기록")
    ap.add_argument("--probe", action="store_true", help="주문마다 받은 값을 그대로 한 번 보여 주고 종료")
    args = ap.parse_args(argv)
    args.backend = args.backend or "sim"

    try:
        clients = connect.make_clients(args)
    except ImportError:
        print("연결 실패: COM 포트 연결에는 pyserial 이 필요합니다 (python -m pip install pyserial)", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        print(f"연결 실패: {e}", file=sys.stderr)
        return 2
    print(f"# {connect.describe(args)}")

    try:
        if args.probe:
            for c in clients:
                print("\n".join(c.probe()))
            return 0

        logger = HourlyCsvLogger(args.log_dir) if args.log_dir else None
        print(f"{'시각':<10}{'장치':<8}{'PV':>9}{'설정':>9}{'Ic[A]':>8}{'Uc[V]':>8}{'전력[W]':>9}  상태")
        n = 0
        while True:
            now = dt.datetime.now()
            for c in clients:
                d = c.read()
                print(f"{now:%H:%M:%S}  {d['name']:<8}{d['pv']:>9.1f}{d['sp']:>9.1f}{d['ic']:>8.2f}"
                      f"{d['uc']:>8.1f}{d['power']:>9.1f}  {_state(d)}")
                if logger:
                    logger.write(d, now)
            n += 1
            if args.count and n >= args.count:
                break
            time.sleep(args.interval)
        if logger:
            print(f"# 기록: {logger.current_path}")
            logger.close()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        for c in clients:
            c.t.close()


if __name__ == "__main__":
    raise SystemExit(main())
