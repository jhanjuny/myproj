# HEAT3-PS 모니터 W3 (데모)

effusion cell 전원장치 **Prevac HEAT3-PS**의 온도·설정 온도·전류·전압을 PC에서 읽어
화면과 CSV로 남기는 프로그램입니다. QCM 모니터(TMC13-Monitor)와 같은 방식입니다.

> **데모입니다.** 2026-12-09 실장비(일련번호 10138, 펌웨어 3.2.0_2.6_1.3)에서 대기 상태의 값 읽기까지 확인했습니다.
> 가열 중 값, 오류·경고 표시, 화면 프로그램의 장시간 구동은 아직 실장비로 확인하지 않았습니다.
> **버전**: W1 = 읽기 전용(`dist\W1`, MBE PC 바탕화면 `HEAT3-Monitor\W1`). **W2 = W1 + 원격 조정**(`dist\W2`, 아래 6장). W2 의 원격 조정은 **시뮬레이터로만 시험**했고 실장비에는 아직 한 번도 쓰지 않았습니다.
> **W3 = W2 + 기록 확장**(`dist\W3`, MBE PC 바탕화면 `HEAT3-Monitor\W3`, 2026-12-10): 실장비로 켜 두는 동안 `E:\effuHTcell_log`에 1초마다 기록합니다(아래 3장). 권한을 못 받을 때 앞면 Host Address 선택까지 안내합니다(6장).

![W2 시뮬레이터 화면](docs/gui_w2_sim.png)

## 1. TMC13(QCM)과 무엇이 같은가

| | TMC13 (QCM) | HEAT3-PS (전원장치) |
|---|---|---|
| 제조사·프로토콜 | Prevac 직렬 프로토콜 | 같음 (프레임·CRC·자료형 동일) |
| 연결 | 랜선, TCP 10.10.80.70:1025 | 랜선, TCP 10.10.80.63:1025 |
| 읽는 방법 | PC가 1초마다 묻고 장치가 답함 | 같음 |
| 읽는 값 | 두께·증착률·주파수 | PV 온도·설정 온도·Ic·Uc·운전 상태·오류/경고 |

읽기는 장치가 로컬 모드여도 항상 허용됩니다(매뉴얼 6.2.1, 실장비에서 Remote Control off 상태로 확인).
**Remote Control은 켜지 마세요** — 켜면 앞면 터치 조작이 잠깁니다. 이 프로그램에는 필요 없습니다.

## 2. 연결 (MBE PC 기준, 2026-12-09 완료)

- **선**: 랜선 1개. HEAT3-PS 뒷면 왼쪽 COMMUNICATION 모듈의 **ETH** ↔ PC 4포트 랜카드(Intel I350-T4)의 **3번 포트**.
- **장치 설정**: 설치 때 들어 있던 값 그대로 씁니다. **바꾸지 않았습니다.**

  | 항목 (앞면 `Communication`) | 값 |
  |---|---|
  | Interface | Ethernet |
  | Parameters → IP | 10.10.80.63 |
  | Parameters → Mask | 255.255.0.0 |
  | Parameters → Gateway | 10.10.0.1 |
  | Parameters → DHCP | Disable |
  | Parameters → TCP server port | 1025 |
  | Remote Control | off |
  | Address | 200 (= 0xC8) |

- **PC 설정** (랜카드 포트: 1·4번 = RHEED 카메라, 2번 = TMC13 전용 10.10.80.10):
  - 3번 포트 고정 IP **10.10.81.10 / 255.255.255.0** (DHCP 끔)
  - 경로 한 줄 **10.10.80.63/32 → 3번 포트** (재부팅 뒤에도 유지)
  - TMC13과 같은 10.10.80.x 대역을 3번 포트에 통째로 주면 TMC13 통신이 깨지므로, 장치 주소 하나만 따로 보냅니다.
  - 되돌리기: 그 경로를 지우고 3번 포트의 DHCP를 다시 켭니다.
- **앞면 메뉴 여는 법**: 화면 오른쪽 아래 구석의 작은 아이콘 → 아래 띠의 스패너 아이콘 → 목록을 ∨ 로 내려 `Communication`.
  뒤로는 오른쪽 아래 ‹, 나가기는 가운데 아래 ↺. 그림: `docs/menu_setup.png`, `docs/menu_transmission.png`.

랜을 쓸 수 없을 때는 뒷면 **RS232/485**(D-sub 9핀 암컷: 2 = RX, 3 = TX, 5 = GND, 8 = D+, 9 = D−)에
USB–RS232 케이블을 쓸 수 있습니다(Interface = RS232, 57600 bps 8N1). 이 경로는 실장비로 확인하지 않았습니다.

## 3. 실행

압축본에는 실행 파일이 들어 있습니다(설치 없음).

- `HEAT3_Monitor_demo.exe` — 화면. 실행하면 연결 방식을 묻습니다(기본값 10.10.80.63 : 1025).
  장비가 없는 PC에서는 **시뮬레이터**를 고르세요.
- `HEAT3_Probe_demo.exe` — 명령 창용. 점검(`--probe`)과 글자 출력.

```
HEAT3_Probe_demo.exe --backend tcp --devices "HT=10.10.80.63:1025" --probe
HEAT3_Probe_demo.exe --backend tcp --devices "HT=10.10.80.63:1025" --count 10
```

소스에서 실행(Python 3.9 이상, 랜선·시뮬레이터는 추가 설치 없음):

```
python src\heat3_gui.py --backend sim
python src\heat3_gui.py --backend tcp --devices "HT=10.10.80.63:1025"
python src\heat3_cli.py --backend tcp --devices "HT=10.10.80.63:1025" --probe
```

기록(W3): 실장비로 연결하면 **`E:\effuHTcell_log\HEAT3_<날짜>_<시>00.csv`** (1시간마다 새 파일, 1초 간격). E 드라이브가 없거나
시뮬레이터로 돌리면 프로그램 옆 `logs\`. 다른 곳에 쓰려면 `--log-dir`.

| 열 | 뜻 |
|---|---|
| `timestamp` | 시각 (초 단위) |
| `pv`, `pv_unit` | 실제 온도 (앞면 큰 숫자) |
| `setpoint_C` | 목표 온도 (설정 온도) |
| `ic_A`, `uc_V`, `power_W` | 실제 히터 전류·전압·전력 |
| `ic_target_A`, `uc_target_V` | 장치가 내려는 전류·전압 (PID 자동이면 PID 가 정한 값) |
| `pid_P`, `pid_I`, `pid_D` | T 모드 PID 계수 (12/10: 25 / 118 / 10) |
| `operate`, `run`, `mode` | Operate(1 켜짐), Run(1)/Hold(0), 운전 방식(PID 자동 등) |
| `errors`, `warnings`, `ok` | 장치 오류·경고 코드, 통신 성공 여부 |

"PID 출력"(0x0911)은 이 장치가 답하지 않아 기록하지 않습니다(대신 `ic_target_A`가 PID 가 정한 전류입니다).
`--probe` 결과의 온도·Ic·Uc를 앞면 화면과 비교하면 연결이 맞는지 바로 알 수 있습니다.

## 4. 근거와 확인 상태

출처: HEAT3-PS User manual rev. 2 (`서류\메뉴얼\__HEAT3-PS-user-manual-…PDF`) 2.5.8절, 3.13.5절, 6장.
실장비 확인은 2026-12-09, 대기 상태(Operate 꺼짐, 실온).

| 내용 | 상태 |
|---|---|
| 프레임 `BB·길이·C8·호스트·주문 2바이트·DATA·CRC`, TCP로 그대로 전송 | **실장비 확인** |
| 읽기는 등록·원격 모드 없이 허용 | **실장비 확인** (Remote Control off) |
| 온도는 통신에서 켈빈 (PV 295.48 → 22.3 ℃, 설정 273.15 → 0.0 ℃) | **실장비 확인**, 앞면 표시와 일치 |
| 0x41.. 주문의 응답은 `[index]+값`, 0x7F.. 주문은 값만 | **실장비 확인** (둘 다 읽히게 구현) |
| 읽은 주문: PV 0x413A, 설정 0x411B, 열전대 0x4104, Ic 0x4133, Uc 0x412F, Operate 0x4101, Run/Hold 0x4102, 가열 방식 0x410B, 운전 방식 0x410C, 상태 0x7F50, 제품·일련번호·버전·이름 0x7F01~06 | **실장비 확인** |
| 요청은 하나씩: 여러 요청을 한꺼번에 보내면 첫 번째에만 바로 답하고, 나머지 답은 그 뒤 요청마다 한 칸씩 밀려 나옴 | **실장비 확인** — 프로그램은 하나씩 보냄 |
| 한 번 어긋난 답은 같은 연결에서 계속 어긋나고, 다시 접속하면 바로 맞음 | **실장비 확인** — 시간 초과·어긋남이면 연결을 닫고 다음 주기에 다시 접속 |
| 장치 응답 시간 | MBE PC에서 직접: 주문 하나 0~19 ms, 한 주기(주문 9개) 6~45 ms. 다른 PC에서 Tailscale 너머로 읽으면 주문마다 약 1초(왕복 지연) — **프로그램은 MBE PC에서 실행** |
| 가열 중의 Ic·Uc 값 | 미확인 (대기 상태라 0만 봄) |
| 오류·경고 코드 읽기(0x7F51/52), index가 0부터인지 1부터인지 | 미확인 (오류·경고가 없었음) — 둘 다 시도하게 구현 |
| RS232/RS485 연결 | 미확인 |

## 5. 구조

```
src/heat3/protocol.py   프레임 만들기·풀기 (쓰기 주문은 만들지 못하게 막음)
src/heat3/transport.py  TCP · 시리얼, 늦게 온 응답은 건너뜀, 시간 초과·끊김이면 다시 접속
src/heat3/client.py     한 대의 값 읽기, --probe
src/heat3/control.py    W2 원격 조정 (허용한 쓰기 네 가지만)
src/heat3/simulator.py  가상 장치 (W2 제어 흉내 포함)
src/heat3_gui.py        화면 + CSV
src/heat3_cli.py        명령 창용
tests/                  pytest 59개 (장비 없이 실행, 실장비에서 받은 바이트·W2 제어 포함)
```

실행 파일 다시 만들기(이 PC): `D:\conda_envs\torch`의 PyInstaller 사용, PATH에 `D:\conda_envs\torch\Library\bin`을
먼저 넣고 `--onefile --paths src --paths <pyserial 폴더>`로 묶습니다.

## 6. 원격 조정 (W2·W3)

매뉴얼 6.2.1·6.4·6.5 기준. 쓰기에는 세 가지가 모두 필요합니다.

1. **앞면 `Communication → Remote Control` = on.** 켜져 있는 동안 앞면 터치로는 값을 바꿀 수 없습니다(보기만 가능).
   프로그램이 권한을 갖고 있으면 앞면에서 off 로 돌릴 수도 없고, 권한을 놓거나 통신이 10초 넘게 끊겨야 풀립니다.
2. **호스트 등록** — '제어 권한 받기'를 누르면 프로그램이 이 PC 의 ID(`HEAT3W2-<컴퓨터 이름>`)로 등록합니다.
   등록된 호스트가 여럿이면 앞면 `Communication → Host Address`에서 이 PC 를 골라야 합니다.
3. **제어 권한(MASTER)** — 등록 뒤 자동으로 받습니다. 프로그램은 5초 이하 간격으로 계속 읽어 권한을 유지하고,
   창을 닫으면 권한을 놓습니다. 프로그램이 죽어도 10초 뒤 장치가 권한을 풀고, 앞면에서 Remote Control 을 off 로 돌릴 수 있습니다.

| 할 수 있는 것 | 확인 창 | 안전장치 |
|---|---|---|
| 설정 온도 보내기 | 있음 (지금 값 → 새 값, 램프 속도) | 0 ℃ 이상·프로그램 상한(기본 1500 ℃, `--max-setpoint`) 이하, **장치 램프가 0이면 거부** |
| Operate 켜기 | 있음 | — |
| Operate 끄기 | **없음** (멈추는 쪽이라 바로 보냄) | — |
| Run / Hold | Run 만 있음 | — |
| 제어 권한 받기 / 놓기 | 받기만 있음 | — |

전류·전압 한계, PID, 운전 방식, 램프 값 등 **다른 쓰기 주문은 코드에서 만들 수 없게 막았습니다**(`src/heat3/control.py`의 `WRITABLE`).

**12/10 실장비 첫 시도에서 알게 된 것**
- Remote Control 이 on 이면 장치는 **앞면 `Host Address`에 고른 호스트**가 10초 안에 계속 통신하기를 기다리고, 끊기면
  "Remote communication is broken. The Device returned to local control." 를 띄우고 스스로 off 로 돌아갑니다.
  그래서 프로그램을 닫은 채 Remote 만 켜 두면 곧 꺼집니다(안전 쪽 동작).
- 앞면 Host Address 는 1 이었고, '제어 권한 받기'로 등록된 이 PC 가 다른 번호를 받으면 권한 요청이 0x98(로컬)로 거절됐습니다.
  → **앞면 `Communication → Host Address`를 눌러 목록에서 이 PC(ID `HEAT3W2-<컴퓨터 이름>`)를 고른 뒤** Remote Control 을 on,
  '제어 권한 받기'. W3 는 거절되면 이 PC 의 호스트 번호와 ID 를 화면에 알려 줍니다. (W3 도 ID 는 `HEAT3W2-…` 그대로 — 바꾸면 또 등록됨)

**실장비에서 확인할 것 (아직 안 함)**
- 설정 온도 쓰기 주문 0x411B 를 장치가 받는지. 매뉴얼 표 6.59 에는 '읽기'로 적혀 있습니다.
  거부되면 화면에 "읽기 전용 항목"이라고 뜨고 아무것도 바뀌지 않습니다.
  매뉴얼의 다른 설정 온도 주문(PID 묶음 0x0901)에는 이 장치가 답하지 않았습니다(12/9).
- 첫 시험은 셀이 식은 상태, Operate 꺼짐에서 설정 온도를 현재 값과 비슷한 낮은 값으로 보내 앞면 표시가 바뀌는지만 봅니다.
- 12/9 기준 장치 램프는 10 ℃/min 입니다(0x411C = 10, 단위 0x411D = /min).

