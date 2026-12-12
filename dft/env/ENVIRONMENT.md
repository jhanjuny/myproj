# DFT 실행 환경 (재현 가이드)

이 프로젝트의 모든 DFT 계산은 **이 PC(lab-esc)의 WSL2 Ubuntu** 안에서 실행됩니다.
Windows 네이티브가 아니라 WSL2 리눅스에서 도는 이유는, Quantum ESPRESSO 같은
오픈소스 DFT 코드가 conda-forge에서 리눅스 빌드만 제공하기 때문입니다.

## 확정된 환경

| 항목 | 값 |
|------|-----|
| 호스트 | lab-esc (이 PC), AMD Ryzen 5 7600 (6코어/12스레드), RAM 31 GB |
| WSL2 | Ubuntu (기본 배포판) |
| conda | miniforge (`~/miniforge3`, WSL 홈에 설치, sudo 불필요) |
| conda env | `dft` → `~/miniforge3/envs/dft` |
| Python | 3.14 (dft env) |
| **Quantum ESPRESSO** | **v7.5** (conda-forge `qe`) — pw.x, hp.x, dos.x, projwfc.x, bands.x, ph.x ... |
| MPI | Open MPI 5.0.10 |
| ASE | 3.29.0 |
| numpy / spglib / seekpath | 2.5.1 / 2.7.0 / 설치됨 |
| pseudopotentials | SSSP 1.3.0 PBE **efficiency** (53 UPF) → `dft/pseudos/` |

## 처음부터 재현하기

```bash
# 1) WSL2 Ubuntu 진입 (Windows PowerShell)
wsl -d Ubuntu

# 2) miniforge 설치 (WSL 홈, sudo 불필요)
curl -fsSL -o /tmp/miniforge.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"

# 3) dft 환경 생성 (QE + ASE + 도우미)
"$HOME/miniforge3/bin/mamba" create -y -n dft -c conda-forge \
  qe ase numpy matplotlib spglib seekpath

# 4) pseudopotential 내려받기 (repo 루트에서)
bash dft/env/fetch_sssp.sh
```

## 계산 실행

```powershell
# Windows PowerShell (repo 루트)
.\dft\run.ps1 dft\materials\00_si_bulk\run_si.py
```

```bash
# 또는 WSL 안에서 직접
cd <repo>
~/miniforge3/envs/dft/bin/python dft/materials/00_si_bulk/run_si.py
```

## 파일 배치 규칙 (I/O)

- **입력·사람이 읽는 출력** (`espresso.pwi`, `espresso.pwo`, `report.html` 등)
  → repo 안 `materials/<물질>/outputs/` (git ignore, 재생성 가능).
- **대용량 임시 파일** (파동함수 `*.wfc`, `*.save/`) → WSL 로컬 `~/dft_scratch/<label>/`.
  `/mnt/d` 경계 I/O를 피해 속도가 빠르고 repo가 깨끗하게 유지됩니다.

## 자원 관련 메모

- WSL2는 기본적으로 Windows RAM의 절반(~15 GB)만 인식합니다. 큰 셀/hybrid
  functional로 부족하면 Windows 사용자 폴더에 `.wslconfig`를 만들어
  `[wsl2]\nmemory=24GB\nprocessors=12` 처럼 상향할 수 있습니다 (`wsl --shutdown` 후 적용).
- pw.x는 MPI 병렬(`mpirun -np N`)로 실행합니다. Ryzen 5 7600 기준 물리코어 6개가
  상한이며, 기본 `nprocs=4`는 여유를 둔 값입니다. `--nprocs 6`으로 올릴 수 있습니다.
- WSL에서 Open MPI cpu-binding 실패를 피하려고 `--bind-to none --oversubscribe`를
  사용합니다 (`qe_lab/paths.py`).
