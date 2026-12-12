# DFT 개념 & 파라미터 용어집 (살아있는 문서)

이 문서는 계산에 등장하는 **모든 파라미터와 개념**을 이해하기 위한 용어집입니다.
새 물질/계산에서 새 개념이 나오면 여기에 계속 추가합니다.
코드 상의 파라미터 해설은 [`qe_lab/param_docs.py`](qe_lab/param_docs.py)에 데이터로도
들어 있어, 각 계산의 `report.html`이 실제 사용값 옆에 이 설명을 함께 보여줍니다.

> 표기: **Ry** = Rydberg (에너지), **eV** = electron volt (1 Ry ≈ 13.6057 eV),
> **Bohr** = 원자 단위 길이 (1 Bohr ≈ 0.529 Å), **μB** = Bohr magneton (자기모멘트).

---

## 0. 큰 그림 — DFT가 실제로 푸는 것

- 다전자 Schrödinger 방정식은 직접 못 푼다. DFT는 이를 **전자밀도 n(r)** 하나의
  문제로 바꾼다 (Hohenberg-Kohn 정리).
- 실제 계산은 **Kohn-Sham 방정식**: 상호작용하는 전자들을, 같은 밀도를 주는
  "가짜 비상호작용 전자 + 유효 퍼텐셜" 문제로 치환해 푼다.
- 유효 퍼텐셜이 밀도에 의존하고, 밀도는 다시 그 퍼텐셜에서 나오므로 **자기일관
  (self-consistent, SCF)** 반복으로 수렴시킨다. → 5절.
- 결과물: 총에너지, 전자밀도, 밴드구조(에너지 준위 E(k)), 힘/응력, 자성 등.

---

## 1. Plane-wave 기저와 cutoff — `ecutwfc`, `ecutrho`

- 주기적 결정에서 Kohn-Sham orbital을 **평면파(plane wave)** 들의 합으로 전개한다.
  평면파는 개수가 무한하므로, 운동에너지가 어떤 한계 이하인 것만 쓴다.
- **`ecutwfc`** [Ry]: 파동함수 전개에 쓰는 평면파의 운동에너지 상한.
  클수록 기저가 커져 **정확도↑, 비용↑**. → 반드시 *수렴 테스트*로 정당화한다.
- **`ecutrho`** [Ry]: 전자밀도·퍼텐셜을 담는 FFT 격자의 cutoff.
  - norm-conserving pseudo: `ecutrho = 4 × ecutwfc`로 충분.
  - **ultrasoft / PAW**: 밀도가 더 뾰족해서 `8~12 × ecutwfc`가 필요.
- 우리는 값을 찍지 않고 **SSSP가 pseudo별로 검증한 값**을 쓴다 (2절). 화합물은
  원소별 권장값의 **최댓값**을 채택 (모든 원소가 같은 기저 위에 잘 표현돼야 하므로).

## 2. Pseudopotential, UPF, SSSP

- **Pseudopotential**: 화학결합에 관여하지 않는 코어 전자 + 핵을, 매끈한 유효
  퍼텐셜로 대체. 덕분에 평면파 개수를 크게 줄인다.
  - 종류: **norm-conserving(NC)**, **ultrasoft(US)**, **PAW**. US/PAW는 부드러워
    `ecutwfc`는 낮지만 `ecutrho`가 높다.
- **UPF**: Quantum ESPRESSO가 읽는 pseudopotential 파일 형식(`*.UPF`).
- **SSSP** (Standard Solid State Pseudopotentials): 원소별로 잘 검증된 pseudo를
  모아 놓고, **권장 `ecutwfc`/`ecutrho`까지 함께 제공**하는 큐레이션 라이브러리.
  - `efficiency`(빠름, 일상용) vs `precision`(더 정밀, 비쌈). 우리는 efficiency로 시작.
  - pseudo와 XC 함수는 **일치**해야 한다 (PBE pseudo → PBE 계산). → 6절.

## 3. Brillouin zone과 k-point 샘플링 — `kpts`, `koffset`

- 주기 결정의 전자 상태는 파수 **k**로 라벨된다. 총에너지·밀도는 Brillouin
  zone(BZ) 전체에 대한 k 적분이며, 이를 **유한한 격자로 이산 샘플링**한다.
- **`kpts`**: **Monkhorst-Pack** 격자 `n1×n2×n3`. 클수록 정확·비용↑.
  - 셀이 **작을수록** BZ가 커서 더 촘촘한 격자가 필요 (역격자는 실격자에 반비례).
  - **금속**은 Fermi 면 때문에 절연체보다 훨씬 조밀해야 한다.
- **`koffset`**: 격자를 반칸 이동. `(1,1,1)`이면 Γ점을 피해 대칭적으로 더 효율적인
  샘플링. 단, 고정 점유(절연체)·nscf에서는 Γ 포함이 필요할 때가 있다.
- k-point도 `ecutwfc`처럼 **수렴 테스트**의 대상이다.

## 4. 점유(occupation)와 smearing — `occupations`, `smearing`, `degauss`

- 각 k에서 에너지 준위를 낮은 것부터 전자로 채운다. 이 "채움 방식"이 occupation.
- **`occupations='fixed'`** — 절연체/반도체. 정수 점유, 밴드갭이 명확할 때.
- **`occupations='smearing'`** — 금속. Fermi 준위 근처를 **부드럽게** 채워
  BZ 적분을 안정화한다. 금속에 `fixed`를 쓰면 SCF가 진동·발산한다.
  - **`smearing`**: `gaussian`, `mp`(Methfessel-Paxton), `mv`(Marzari-Vanderbilt
    cold), `fd`(Fermi-Dirac). 금속 총에너지에는 `mv`/`mp`가 `degauss` 의존성이 작다.
  - **`degauss`** [Ry]: smearing 폭. 크면 k-수렴은 쉬워지나 물리적으로 뭉개짐↑.
    전형값 0.005~0.02 Ry. `degauss`와 k-point는 **함께** 수렴시켜야 한다.
- 실무 팁: 금속인지 절연체인지 모를 땐 `smearing`이 안전한 범용 기본값
  (Si 예제도 이걸로 시작). 확정된 절연체의 정확한 갭은 `fixed`로 다시 확인한다.

## 5. SCF 수렴 — `conv_thr`, `mixing_beta`, `electron_maxstep`

- SCF: (밀도 추측 → 퍼텐셜 → Kohn-Sham 풀이 → 새 밀도) 반복.
- **`conv_thr`** [Ry]: 반복 간 추정 총에너지 차가 이보다 작으면 수렴 완료.
  표준 `1e-6`, 힘/포논은 `1e-8~1e-10`.
- **`mixing_beta`**: 새 밀도를 섞는 비율. 작으면 안정(느림), 크면 빠름(발산 위험).
  기본 0.7. **전이금속 산화물/자성계**에서 진동하면 0.2~0.3으로 낮춘다.
- **`electron_maxstep`**: 최대 반복 횟수. 못 맞추면 미수렴 종료 — 보통은
  초기 자성/mixing을 손보는 게 정답이지 무작정 늘리는 게 답이 아니다.

## 6. 교환-상관(XC) 범함수 — LDA / GGA / PBE, 그리고 한계

- Kohn-Sham에서 유일하게 근사가 들어가는 항이 **XC 범함수**.
- 계층: **LDA**(국소 밀도) → **GGA**(밀도+기울기, 대표적으로 **PBE**) →
  meta-GGA(SCAN) → hybrid(HSE, 정확하지만 매우 비쌈).
- 우리는 **PBE**로 시작 (SSSP PBE pseudo와 짝).
- **중요한 한계**: (반)도체의 밴드갭을 **과소평가**한다. 예) Si 실험 객 ~1.1 eV인데
  PBE는 ~0.6 eV. 이는 버그가 아니라 XC 근사의 알려진 성질이다.
- **강상관 전자**(3d/4f)는 PBE만으로 부족 → **DFT+U**로 보정 (10절).

## 7. 단위 — Ry vs eV, Bohr vs Å

- QE는 내부적으로 **Ry / Bohr**(원자단위)를 쓴다. 총에너지 로그의 `!  total energy`
  는 Ry. 우리 리포트는 **eV와 Ry를 함께** 표기.
- 1 Ry = 13.6057 eV, 1 Bohr = 0.52918 Å, 1 Ha(Hartree) = 2 Ry.
- **총에너지의 절대값은 pseudo마다 기준(코어 제거량)이 달라 비교 불가**.
  의미 있는 건 **에너지 차이**(구조 A vs B, 자성상 vs 비자성상 등).

## 8. 계산 워크플로우 — scf → nscf/bands → dos/projwfc

- **scf**: 전자밀도를 자기일관으로 확정 (지금까지 한 것).
- **nscf / bands**: 확정된 밀도 위에서, 촘촘한 k-격자(nscf, DOS용) 또는 고대칭 경로
  (bands, 밴드구조용)의 에너지를 고정밀로 계산.
- **dos.x / projwfc.x**: 상태밀도(DOS), 원소·궤도별 분해(PDOS) 산출.
- 구현됨: `materials/01_cr2o3/dos.py`가 scf→nscf→dos.x→projwfc.x를 자동 실행하고
  총 DOS + Cr 3d/O 2p PDOS 그림·리포트를 생성한다(갭 3.35 eV 확인).
- **bands.x**: scf(밀도 확정) → `calculation='bands'`(고대칭 k-경로 위 고유값, K_POINTS
  crystal 명시적 리스트) → bands.x(지그재그 고유값을 연속 밴드로 재정렬 + 대칭 라벨).
  고대칭 경로는 ASE `atoms.cell.bandpath()`가 spglib으로 격자를 인식해 자동 결정
  (Bravais 격자별 Setyawan-Curtarolo 표준 경로). 구현: `materials/01_cr2o3/bands.py`.
  **함정**: `&BANDS` namelist의 `spin_component`는 기본값 1(spin up만) — nspin=2에서
  spin down도 보려면 반드시 spin_component=2로 **한 번 더** 실행해야 한다.

## 밴드구조에서 본 반강자성의 특징

- 강자성(FM)은 spin up/down 밴드가 교환분열(exchange splitting)로 에너지축에서
  갈라진다. 하지만 **반강자성(AFM)은 그렇지 않다** — 두 자성 부격자를 맞바꾸는
  대칭이 있어서, 셀 전체 관점의 spin-up/down 밴드가 서로 정확히 겹친다.
  자성의 흔적은 스핀 분리가 아니라 (1) 국소 자기모멘트(원자별 up/down 점유차),
  (2) DFT+U에 따른 밴드갭 변화로 나타난다. (Cr2O3 U 스캔·밴드구조 결과 참고)

## 9. 자성(magnetism) — `nspin`, `starting_magnetization` *(Cr2O3부터 사용)*

- **`nspin=1`**: 비자성(spin-unpolarized). Si가 이 경우.
- **`nspin=2`**: collinear 자성 — up/down 스핀 밀도를 따로 푼다. Cr, Ni 산화물 필수.
- **`starting_magnetization(i)`**: 원소 종류 i의 초기 스핀 편극(−1~+1). SCF의
  자성해 탐색 **출발점**. 초기값이 나쁘면 엉뚱한(준안정) 자성상으로 수렴할 수 있다.
- **반강자성(AFM)**: 같은 원소를 up/down 두 종류(`ntyp` 증가)로 나눠
  `+m`, `−m`으로 지정. → Cr2O3, NiO의 실제 바닥상태.
- 결과의 `total magnetization`(알짜)과 `absolute magnetization`(크기 합)을 구분:
  AFM은 알짜≈0이지만 |자성|은 크다.

## 10. 강상관과 DFT+U — Hubbard `U`, `hp.x` *(Cr2O3부터 사용)*

- Cr³⁺(3d³), Ni²⁺(3d⁸)의 3d 전자는 서로 강하게 반발(강상관). PBE는 이 반발을
  과소평가해 **밴드갭을 과소평가**한다 — 심하면 절연체를 금속으로까지 오판한다.
  (우리 Cr₂O₃ U 스캔: PBE U=0에서 갭 1.6 eV로 축소 → U를 켜면 실험 ≈3.4 eV로 회복.
  물질에 따라 PBE가 아예 금속을 내놓기도 한다. materials/01_cr2o3 참고.)
- **DFT+U**: 지정한 국소 궤도(예: Cr 3d)에 on-site 반발 **U**를 더해 보정.
  밴드갭이 열리고 자성 바닥상태가 올바르게 잡힌다.
- QE 7.x는 **`HUBBARD` 카드**로 지정: 예) `HUBBARD (ortho-atomic)` 다음 줄에
  `U Cr-3d 3.5`. (ASE에서는 `additional_cards`로 주입.)
- **U를 어떻게 정하나?** ① 문헌/실험 맞춤값, 또는 ② **`hp.x`의 linear-response**로
  이론적으로 스스로 계산(self-consistent U). 임의로 큰 U를 주면 결과가 U에 끌려간다.
  **완료**: Cr2O3에서 U~0 참조 SCF → hp.x로 U(Cr 3d) 산출, q-mesh 수렴까지 확인:
  Γ-only(1×1×1)=6.398 eV → 2×2×2(대칭축소 4개 q-점)=6.582 eV (+2.9%, 안정적 수렴).
  둘 다 문헌값(3.5 eV)보다 큼 — 계산 오류가 아니라 pseudopotential·projector 방식 등
  방법론 차이로 보임. `materials/01_cr2o3/hp_u.py` 참고, 결과 누적은 `u_convergence.json`.

## 11. 진단 습관 (매 계산 확인)

- SCF가 **수렴**했는가? (`convergence has been achieved`)
- 금속/절연체 처리(`occupations`)가 물질 성격과 맞는가?
- 힘(`tprnfor`)·응력(`tstress`)이 평형에 가깝나? (구조가 타당한지)
- 자성계면 알짜/절대 자기모멘트가 기대와 맞나?
- `ecutwfc`, `kpts`를 **수렴 테스트**로 정당화했나? (숫자를 믿기 전에)

---

### 코드 ↔ 개념 매핑

| 코드 위치 | 담당 |
|-----------|------|
| `qe_lab/pseudos.py` | SSSP JSON에서 pseudo·권장 cutoff 선택 (1,2절) |
| `qe_lab/runner.py` | namelist 조립, SCF 실행, 출력 파싱 (4,5절) |
| `qe_lab/param_docs.py` | 파라미터별 한국어 해설 데이터 |
| `qe_lab/report.py` | 사용값 + 해설을 합친 `report.html` 생성 |
| `qe_lab/paths.py` | QE 실행 명령, pseudo/scratch 경로 |
