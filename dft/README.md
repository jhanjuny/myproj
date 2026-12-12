# DFT 프로젝트 — Quantum ESPRESSO + ASE

Cr 계열 산화물에서 시작해 nickelate, 그리고 장기적으로 임의의 물질까지 다루기 위한
**신규 연구용 DFT 프로젝트**입니다. 설계 원칙은 하나: *계산은 스스로를 설명해야 한다.*
매 계산이 사용한 **모든 파라미터를 그 의미·선택 근거와 함께** `report.html`로 남깁니다.

> 개념을 처음 본다면 [`CONCEPTS.md`](CONCEPTS.md)부터. 환경 재현은
> [`env/ENVIRONMENT.md`](env/ENVIRONMENT.md).

## 무엇으로 계산하나

| 구성 | 선택 | 이유 |
|------|------|------|
| DFT 엔진 | **Quantum ESPRESSO v7.5** | 무료·문헌표준, plane-wave(개념이 교과서와 1:1), DFT+U·hp.x 내장 |
| 오케스트레이션 | **ASE 3.29** (Python) | 구조 생성→실행→파싱→플롯을 파이썬으로 투명하게 |
| pseudopotential | **SSSP 1.3.0 PBE efficiency** | 원소별 검증된 cutoff 제공 → 재현성 |
| 실행 환경 | **WSL2 Ubuntu + conda** | 이 PC(Windows)에서 리눅스 DFT 코드를 무설치급으로 |

## 빠른 실행

```powershell
# Windows PowerShell, repo 루트에서
.\dft\run.ps1 dft\materials\00_si_bulk\run_si.py
```

끝나면 `dft/materials/00_si_bulk/outputs/report.html`을 브라우저로 연다.
(WSL에서 직접 실행하는 법은 `env/ENVIRONMENT.md` 참고.)

## 디렉토리 구조

```
dft/
├─ README.md              이 파일
├─ CONCEPTS.md            DFT 개념·파라미터 용어집 (살아있는 문서)
├─ run.ps1                WSL dft env로 스크립트를 실행하는 Windows 런처
├─ env/
│  ├─ ENVIRONMENT.md      환경 재현 가이드
│  └─ fetch_sssp.sh       SSSP pseudopotential 내려받기
├─ pseudos/               SSSP UPF + JSON  (git ignore, fetch로 재생성)
├─ qe_lab/                교육용 QE+ASE 툴킷
│  ├─ paths.py            실행 명령·경로 탐색
│  ├─ pseudos.py          SSSP 메타데이터(권장 cutoff) 읽기
│  ├─ param_docs.py       파라미터 한국어 해설 데이터
│  ├─ runner.py           namelist 조립·SCF 실행·출력 파싱
│  └─ report.py           report.html / parameters.html / summary.md 생성
└─ materials/
   └─ 00_si_bulk/         ① 툴체인 검증 (완료)
      ├─ README.md
      ├─ run_si.py
      └─ outputs/         (git ignore)
```

## 물질 로드맵

| 단계 | 물질 | 새로 배우는 개념 | 상태 |
|------|------|------------------|------|
| 00 | **bulk Si** | plane-wave cutoff, k-point, smearing, SCF | ✅ 완료 |
| 01 | **Cr₂O₃** (corundum) | 자성(nspin), 반강자성, **DFT+U** | 예정 |
| 02 | **NiO** (rocksalt) | AFM-II, U 비교, 밴드갭 | 예정 |
| 03 | **LaNiO₃ / La₂NiO₄** 등 nickelate | 페로브스카이트, 다밴드, 산소 8면체 | 예정 |
| .. | 범용 확장 | 밴드구조·DOS·구조최적화·hp.x self-consistent U | 계획 |

## 각 계산이 남기는 산출물

- `espresso.pwi` — pw.x가 실제로 읽은 입력 파일
- `espresso.pwo` — pw.x의 전체 출력 로그
- `parameters.html` — **모든 입력 파라미터 + 한국어 해설** 단독 문서
- `report.html` — 결과 요약 + 구조 + 파라미터 해설 + 원본 (한 파일로 자기설명)
- `summary.md` — 핵심 숫자 요약
