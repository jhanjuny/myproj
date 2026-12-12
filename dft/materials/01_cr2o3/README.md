# 01 · Cr₂O₃ (corundum) — 자성 + DFT+U

Cr 계열 산화물의 출발점. Si에서 익힌 기본기 위에 **세 가지 새 개념**을 얹는다.

| 새 개념 | 이 계산에서 | 배경 |
|---------|-------------|------|
| `nspin=2` | up/down 전자밀도 분리 | CONCEPTS.md §9 |
| 반강자성(AFM) | c축 따라 4개 Cr을 **+ − + −** | §9 |
| **DFT+U** | Cr 3d에 Hubbard U (기본 3.5 eV) | §6, §10 |

## 물리적 배경

- **구조**: corundum, 공간군 R‑3c(#167). 육방 셀 a≈4.958 Å, c≈13.594 Å.
  primitive rhombohedral 셀 = **Cr₄O₆ (10원자)**. Cr는 12c(0,0,z≈0.3475),
  O는 18e(x≈0.3053,0,¼) Wyckoff.
- **자성 바닥상태**: 반강자성. c축을 따라 네 Cr의 스핀이 **+ − + −** (인접 Cr 반평행).
  Cr³⁺은 3d³(S=3/2) → 국소 자기모멘트 ≈ 3 μB (공유결합성으로 실측 ~2.8 μB).
- **왜 +U인가**: 순수 PBE는 3d 전자의 on‑site 반발을 과소평가해 밴드갭을 **실험(≈3.4 eV)
  보다 작게** 예측한다(우리 계산에서 U=0일 때 ~1.6 eV). +U가 이를 보정해 갭·모멘트를
  실험 쪽으로 되돌린다. → 아래 U 스캔에서 정량 확인.

## 실행

```powershell
.\dft\run.ps1 dft\materials\01_cr2o3\run_cr2o3.py
# 옵션: --u 4.0 (U값)  --kpts 6  --moment 3  --nprocs 6  --mixing-beta 0.3
```

## 핵심 파라미터 선택 이유

- **U = 3.5 eV** — Cr₂O₃ 문헌에서 흔히 쓰는 범위(3~5 eV)의 대표값으로 *시작*.
  임의 확정이 아니며, 뒤에서 `hp.x` linear‑response로 **self‑consistent하게 산출**할 예정.
- **`mixing_beta = 0.3`** — 전이금속 산화물/자성계는 SCF가 잘 진동한다. Si의 0.7보다
  낮춰 안정화.
- **`occupations = smearing`** — 첫 SCF의 견고함을 위해. 정확한 밴드갭·DOS는
  이후 fixed occ / nscf+dos 단계에서. (smearing SCF는 Fermi 준위를 출력)
- **AFM species 분리** — ASE가 초기 스핀 부호에 따라 Cr을 `Cr`/`Cr1`로 자동 분리,
  HUBBARD 카드는 두 라벨 모두에 U를 건다.

## 확인된 결과 (U = 3.5 eV, 4×4×4 k, 6 MPI ranks)

- 총에너지 **−12953.01 eV** (−952.03 Ry), SCF **12 iterations** 수렴, 벽시계 ~14초.
- **총 자기모멘트 = 0.000 μB** → 반강자성 알짜 0 (정렬 정확).
- **절대 자기모멘트 = 12.36 μB** = 4 Cr × **≈3.09 μB** → Cr³⁺(3d³, S=3/2) 고스핀 모멘트와 일치.
- DFT+U 작동 확인: `HUBBARD ENERGY ≈ 0.49 Ry`, occupied Hubbard levels ≈ 16.6
  (Cr 3d projector 인식, HUBBARD 카드 주입 정상).
- Fermi 에너지 ≈ 12.98 eV. (smearing이라 갭 대신 Fermi 출력 — 갭 정량화는 아래 후속)

> 물리 검증 통과: net-zero + 국소 ~3 μB 조합은 Cr₂O₃ AFM 절연 바닥상태의 교과서적 특징.

## U 스캔 결과 (완료)

`u_scan.py`로 U=0/2/3.5/5 eV에서 각각 SCF → 밴드갭·모멘트 비교
(`outputs_uscan/uscan_report.html`, `uscan.png`):

| U (eV) | 밴드갭 (eV) | \|m\|/Cr (μB) |
|--------|------------|---------------|
| 0 (순수 PBE) | 1.607 | 2.875 |
| 2 | 2.572 | 3.027 |
| 3.5 | 3.173 | 3.090 |
| 5 | 3.588 | 3.132 |

- **갭**: U가 커질수록 단조 증가. U≈3.5~5에서 실험값(≈3.4 eV) 근처.
- **모멘트**: U와 함께 Cr³⁺ 이상값 3 μB로 수렴(2.88→3.13).
- **결론**: PBE는 갭을 과소평가(1.6 eV), +U가 실험 쪽으로 교정 — DFT+U의 필요성 정량 확인.
  (총에너지는 U마다 Hamiltonian이 달라 직접 비교 불가.)

## DOS / PDOS 결과 (완료)

`dos.py` (scf→nscf 8×8×8 tetrahedra→dos.x→projwfc.x). `outputs_dos/dos_report.html`, `dos.png`:

- **밴드갭 ≈ 3.35 eV** (tetrahedra 총 DOS) — 실험 ≈3.4 eV와 잘 일치.
- **가전자대**: O 2p 지배(+ Cr 3d 혼성). **전도대 바닥**: Cr 3d 지배(+2 eV 부근 피크).
- 즉 O 2p → Cr 3d 성격의 **charge-transfer/Mott 혼합형** 절연갭.
- 스핀 up/down 대칭 → AFM 확인.

```
.\dft\run.ps1 dft\materials\01_cr2o3\dos.py            # 전체 파이프라인
.\dft\run.ps1 dft\materials\01_cr2o3\dos.py --plot-only # QE 재실행 없이 그림/리포트만
```

## 밴드구조 결과 (완료)

`bands.py` (scf → bands(RHL1 고대칭경로 G-L-B1|B-Z-G-X|Q-F-P1-Z|L-P) → bands.x, spin up/down 둘 다).
`outputs_bands/bands_report.html`, `bands.png`:

- **spin up(실선)·down(점선)이 완전히 겹침** — AFM의 정상적 특징. 두 Cr 부격자를
  맞바꾸는 대칭 때문에 셀 전체 관점에서 up/down 밴드가 강자성처럼 갈라지지 않는다.
  (자성은 스핀 분리가 아니라 국소 모멘트·U에 따른 갭 열림으로 나타남 — U 스캔 참고.)
- **간접갭(indirect gap)**: VBM ~X 부근, CBM F 부근. 경로 기준 대략적 갭 ≈3.17 eV
  (촘촘한 nscf 기반 DOS 갭 ≈3.35 eV가 더 정확).
- 밴드가 전반적으로 좁고(flat) 분산이 작음 — 국소화된 Cr 3d/O 2p 특성과 일치.

```
.\dft\run.ps1 dft\materials\01_cr2o3\bands.py              # 전체 파이프라인
.\dft\run.ps1 dft\materials\01_cr2o3\bands.py --bandsx-only # scf/bands 재사용, bands.x만 재실행
.\dft\run.ps1 dft\materials\01_cr2o3\bands.py --plot-only   # 그림/리포트만 재생성
```

## hp.x로 U 산출 + q-mesh 수렴 확인 (완료)

`hp_u.py`가 U~0 참조 SCF → `hp.x` linear-response를 실행, q-mesh를 늘려가며 신뢰도를 확인:

| q-mesh | U(Cr 3d) | 비고 |
|--------|----------|------|
| Γ-only (1×1×1) | 6.398 eV | 첫 추정치 |
| 2×2×2 (대칭축소 4개 q-점, ~34분) | 6.582 eV | +2.9% 변화 — 이미 수렴에 가까움 |

- 두 값 다 지금까지 쓴 **문헌값(3.5 eV)보다 훨씬 큼**. q-mesh를 늘려도 결과가 크게
  안 바뀐 걸 보면 계산 자체는 안정적으로 수렴한 것으로 보이고, 문헌값과의 차이는
  pseudopotential·projector(ortho-atomic)·구조 세부사항 등 방법론 차이에서 올 가능성.
- 결과 누적: `outputs_hp/u_convergence.json`. 원본 χ0/χ 행렬: `outputs_hp/cr2o3_hp.Hubbard_parameters.dat`.
  리포트(수렴 비교표 포함): `outputs_hp/hp_report.html`.

```
.\dft\run.ps1 dft\materials\01_cr2o3\hp_u.py --dry-run          # perturbation 개수만 확인
.\dft\run.ps1 dft\materials\01_cr2o3\hp_u.py                    # Γ-only (scf U~0 + hp.x)
.\dft\run.ps1 dft\materials\01_cr2o3\hp_u.py --nq 2 2 2 --skip-scf  # 더 조밀한 q-mesh
.\dft\run.ps1 dft\materials\01_cr2o3\hp_u.py --report-only      # 리포트만 재생성
```

## hp.x U(=6.582 eV)로 SCF/DOS/밴드 재계산 — 자기일관성 확인 (완료)

문헌값(3.5 eV) 대신 hp.x가 도출한 이론적 U(2×2×2, 6.582 eV)로 SCF/DOS/밴드구조를 전부
다시 돌렸다. **기존 문헌값 결과(01/03/04)는 그대로 보존**하고, 새 결과는 별도 try(06/07/08)로
저장했다 — 두 U를 나란히 비교할 수 있다.

| try | 내용 | U=3.5 (문헌값) | U=6.582 (hp.x) |
|-----|------|----------------|-----------------|
| 06/01 SCF | \|m\|/Cr | 3.09 μB | **3.17 μB** |
| 07/03 DOS | 밴드갭 | 3.35 eV | **4.00 eV** |
| 08/04 밴드 | 갭 성격 | 간접갭(VBM~X, CBM~F) | 간접갭(**VBM~L**, CBM~F) |

**자기일관성 검증**: U 스캔(U=0,2,3.5,5 → 갭 1.61,2.57,3.17,3.59 eV, 기울기 ≈0.28 eV/eV)을
U=6.582까지 외삽하면 ≈4.03 eV로 예측되는데, 실제 정밀 계산값(4.00 eV)과 거의 정확히
일치한다 — 전체 파이프라인(SCF·U스캔·DOS·hp.x)이 서로 모순 없이 맞아떨어진다는 강한 증거.

흥미로운 부가 관찰: U가 커지면서 VBM의 위치가 X 근처에서 L 근처로 이동했다 — 궤도
혼성 성격이 U에 따라 달라짐을 시사(추가 분석 여지).

```
.\dft\run.ps1 dft\materials\01_cr2o3\run_cr2o3.py --u 6.582   # -> 06_scf_afm_u6.582
.\dft\run.ps1 dft\materials\01_cr2o3\dos.py --u 6.582          # -> 07_dos_pdos_u6.582
.\dft\run.ps1 dft\materials\01_cr2o3\bands.py --u 6.582        # -> 08_bands_u6.582
```
(`--u`를 안 주면 전부 기존 문헌값 3.5 eV·try 01/03/04로 동작 — 하위호환 유지.)

## 구조 최적화 vc-relax (완료)

`relax.py`로 U=3.5 eV에서 원자 위치·격자상수를 힘/응력이 0이 될 때까지 이완(BFGS).

- **10 BFGS 스텝**에 수렴, 에너지 −153.05 meV 안정화, 최종 |max force| ≈ 0.0011 Ry/Bohr
- 격자상수 a: 5.360→5.438 Å (**+1.46%**), 각도는 거의 그대로(55.10°→55.21°, +0.2%)
- **해석**: GGA/PBE는 실험보다 격자상수를 살짝(보통 +1~2%) 크게 예측하는 게 잘 알려진
  경향 — 이 결과는 그 전형적 패턴과 정확히 일치. 계산 오류 신호 아님.

```
.\dft\run.ps1 dft\materials\01_cr2o3\relax.py               # U=3.5로 relax
.\dft\run.ps1 dft\materials\01_cr2o3\relax.py --u 6.582      # hp.x U로 relax
.\dft\run.ps1 dft\materials\01_cr2o3\relax.py --report-only  # 리포트만 재생성
```

## 다음 실험 거리

- **다음 물질**: NiO(rocksalt AFM-II, 착수함 — `materials/02_nio/`) → nickelate.
- U=6.582로도 relax해서 격자 변화가 U에 따라 어떻게 바뀌는지 비교.
