"""GUI 스모크 테스트: 시뮬레이터로 N초 돌리고(화면 캡처 후) 스스로 닫는다.

사용: python tests/smoke_gui.py [초=12] [캡처.png] [장치 이름들="HT"]
캡처는 이 프로그램 창 영역만 잘라 저장한다(Pillow 필요, 없으면 건너뜀).
"""
import argparse
import sys
import tempfile
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import heat3_gui as gui                    # noqa: E402
from heat3 import connect, protocol        # noqa: E402


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
    shot = sys.argv[2] if len(sys.argv) > 2 else None
    names = sys.argv[3] if len(sys.argv) > 3 else "HT"
    args = argparse.Namespace(backend="sim", devices=names, tcp_port=1025, baud=57600,
                              addr=protocol.DEVICE_ADDR, wire_unit="kelvin")
    root = tk.Tk()
    root.geometry("900x560+60+60")
    clients = connect.make_clients(args)
    log_dir = Path(tempfile.mkdtemp(prefix="heat3_smoke_"))
    app = gui.App(root, clients, connect.describe(args), 0.5, log_dir)

    def capture():
        if shot:
            try:
                from PIL import ImageGrab
                root.attributes("-topmost", True)
                root.update()
                x, y = root.winfo_rootx(), root.winfo_rooty()
                ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height())).save(shot)
            except Exception as e:  # noqa: BLE001
                print("캡처 건너뜀:", e)
        app.close()

    root.after(int(seconds * 1000), capture)
    app.run()
    files = list(log_dir.glob("HEAT3_*.csv"))
    rows = sum(len(f.read_text(encoding="utf-8-sig").splitlines()) - 1 for f in files)
    print(f"표본 {len(app.samples)}개, CSV {len(files)}개 {rows}행, 폴더 {log_dir}")
    return 0 if app.samples and rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
