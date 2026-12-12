# 00 · Bulk Si — 툴체인 검증

DFT의 "hello world". 다이아몬드 구조의 2원자 실리콘은 **자성도 강상관도 없는**
반도체라, 모든 파라미터가 가장 단순한 형태로 등장합니다. 이후 Cr₂O₃/nickelate에서
붙일 자성·DFT+U 이전에, 기본기(plane-wave cutoff, k-point, smearing, SCF)를 여기서
확인합니다.

## 실행

```powershell
.\dft\run.ps1 dft\materials\00_si_bulk\run_si.py
# 옵션: --kpts 10 --ecutwfc 40 --nprocs 6 --a 5.43
```

## 이 계산의 파라미터 (핵심)

| 파라미터 | 값 | 의미 (자세히는 CONCEPTS.md) |
|----------|-----|------------------------------|
| 구조 | diamond Si, a=5.43 Å | 2원자 primitive cell |
| `ecutwfc` / `ecutrho` | 30 / 240 Ry | SSSP 권장값 (Si.pbe US pseudo) |
| `kpts` | 8×8×8 (+shift) | Monkhorst-Pack BZ 샘플링 |
| `occupations` | smearing (mv, degauss 0.01) | 금속/절연체 공용 안전 기본값 |
| `conv_thr` | 1e-8 Ry | SCF 수렴 임계 |

## 확인된 결과 (검증)

- 총에너지 ≈ **−310.75 eV** (−22.84 Ry), SCF 5 iterations 만에 수렴.
- 벽시계 ~3초 (2원자, 4 MPI ranks).
- Fermi 에너지 ≈ 6.61 eV.

## 배우는 점 / 다음 실험 거리

- **smearing이라 "밴드갭" 대신 Fermi 준위가 출력된다.** Si는 사실 반도체이므로,
  정확한 갭은 (a) `occupations='fixed'`로 다시 계산하거나 (b) scf→bands 워크플로우로
  밴드구조를 그려 확인해야 한다. PBE는 Si 갭을 ~0.6 eV로 **과소평가**한다(실험 1.1 eV)
  — XC 근사의 알려진 한계 (CONCEPTS.md §6).
- **수렴 테스트**: `--ecutwfc`와 `--kpts`를 바꿔가며 총에너지가 평평해지는 지점을
  찾는 것이 "그 값을 쓰는 이유"를 스스로 납득하는 과정이다. (자동 스윕 예정)
- 총에너지 절대값은 pseudo 기준에 의존하므로, 의미 있는 건 **에너지 차이**뿐이다.
