"""Build and run a Quantum ESPRESSO SCF calculation through ASE.

The runner keeps all defaults explicit and pedagogical: it pulls the tested
plane-wave cutoffs from SSSP, records every parameter it set, runs pw.x, then
parses the raw output so the report can explain what happened.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ase import Atoms
from ase.calculators.espresso import Espresso, EspressoProfile

from . import report
from .paths import PSEUDO_DIR, pw_command, scratch_dir
from .pseudos import pseudopotentials, recommended_cutoffs

RY_TO_EV = 13.605693122994


@dataclass
class ScfResult:
    label: str
    out_dir: Path
    energy_ev: float | None = None
    energy_ry: float | None = None
    fermi_ev: float | None = None
    homo_ev: float | None = None
    lumo_ev: float | None = None
    gap_ev: float | None = None
    total_mag: float | None = None
    abs_mag: float | None = None
    n_scf_iterations: int | None = None
    converged: bool = False
    wall_seconds: float | None = None
    input_data: dict = field(default_factory=dict)
    kpts: tuple = ()
    koffset: tuple = ()
    pseudos: dict = field(default_factory=dict)
    cutoff_sources: list = field(default_factory=list)
    notes: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Output parsing (robust across ASE versions -- read pw.x's own words)
# ---------------------------------------------------------------------------

def _parse_pwo(text: str, result: ScfResult) -> None:
    m = re.findall(r"^\!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", text, re.M)
    if m:
        result.energy_ry = float(m[-1])
        result.energy_ev = result.energy_ry * RY_TO_EV

    m = re.search(r"the Fermi energy is\s+(-?\d+\.\d+)\s+ev", text)
    if m:
        result.fermi_ev = float(m.group(1))

    m = re.search(
        r"highest occupied, lowest unoccupied level \(ev\):\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)",
        text,
    )
    if m:
        result.homo_ev = float(m.group(1))
        result.lumo_ev = float(m.group(2))
        result.gap_ev = result.lumo_ev - result.homo_ev
    else:
        m = re.search(r"highest occupied level \(ev\):\s+(-?\d+\.\d+)", text)
        if m:
            result.homo_ev = float(m.group(1))

    m = re.findall(r"total magnetization\s+=\s+(-?\d+\.\d+)\s+Bohr mag/cell", text)
    if m:
        result.total_mag = float(m[-1])
    m = re.findall(r"absolute magnetization\s+=\s+(\d+\.\d+)\s+Bohr mag/cell", text)
    if m:
        result.abs_mag = float(m[-1])

    m = re.search(r"convergence has been achieved in\s+(\d+)\s+iterations", text)
    if m:
        result.n_scf_iterations = int(m.group(1))
        result.converged = True

    m = re.search(r"PWSCF\s+:.*?(\d+\.\d+)s WALL", text)
    if m:
        result.wall_seconds = float(m.group(1))
    else:
        m = re.search(r"PWSCF\s+:.*?([\dhms.]+)\s+WALL", text)
        if m:
            result.notes.append(f"wall time (raw): {m.group(1)}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_scf(
    atoms: Atoms,
    *,
    label: str,
    out_dir: Path,
    kpts: tuple[int, int, int],
    koffset: tuple[int, int, int] = (0, 0, 0),
    calculation: str = "scf",
    ecutwfc: float | None = None,
    ecutrho: float | None = None,
    occupations: str = "smearing",
    smearing: str = "mv",
    degauss: float = 0.01,
    conv_thr: float = 1e-8,
    mixing_beta: float = 0.7,
    nspin: int = 1,
    starting_magnetization: dict[int, float] | None = None,
    extra_system: dict | None = None,
    extra_electrons: dict | None = None,
    additional_cards: str | None = None,
    nprocs: int = 4,
    title: str = "",
    description: str = "",
) -> ScfResult:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    symbols = list(atoms.get_chemical_symbols())
    pseudos = pseudopotentials(symbols)
    rec_wfc, rec_rho, infos = recommended_cutoffs(symbols)
    if ecutwfc is None:
        ecutwfc = rec_wfc
    if ecutrho is None:
        ecutrho = rec_rho

    # pure MPI: one thread per rank avoids oversubscription slowdowns in WSL
    os.environ["OMP_NUM_THREADS"] = "1"

    control = {
        "calculation": calculation,
        "prefix": label,
        "outdir": str(scratch_dir(label)),
        "verbosity": "high",
        "tprnfor": True,
        "tstress": True,
    }
    system = {
        "ecutwfc": ecutwfc,
        "ecutrho": ecutrho,
        "occupations": occupations,
    }
    if occupations == "smearing":
        system["smearing"] = smearing
        system["degauss"] = degauss
    if nspin == 2:
        system["nspin"] = 2
        if starting_magnetization:
            for idx, mag in starting_magnetization.items():
                system[f"starting_magnetization({idx})"] = mag
    if extra_system:
        system.update(extra_system)

    electrons = {"conv_thr": conv_thr, "mixing_beta": mixing_beta}
    if extra_electrons:
        electrons.update(extra_electrons)

    input_data = {"control": control, "system": system, "electrons": electrons}

    profile = EspressoProfile(command=pw_command(nprocs), pseudo_dir=str(PSEUDO_DIR))
    calc_kwargs = dict(
        profile=profile,
        directory=str(out_dir),
        pseudopotentials=pseudos,
        input_data=input_data,
        kpts=tuple(kpts),
        koffset=tuple(koffset),
    )
    if additional_cards:
        calc_kwargs["additional_cards"] = additional_cards

    atoms = atoms.copy()
    atoms.calc = Espresso(**calc_kwargs)

    result = ScfResult(
        label=label,
        out_dir=out_dir,
        input_data=input_data,
        kpts=tuple(kpts),
        koffset=tuple(koffset),
        pseudos=pseudos,
        cutoff_sources=[
            {
                "symbol": i.symbol,
                "filename": i.filename,
                "cutoff_wfc": i.cutoff_wfc,
                "cutoff_rho": i.cutoff_rho,
            }
            for i in infos
        ],
    )

    t0 = time.time()
    energy = atoms.get_potential_energy()  # triggers pw.x, energy in eV
    result.wall_seconds = time.time() - t0
    result.energy_ev = float(energy)
    result.energy_ry = result.energy_ev / RY_TO_EV

    pwo = out_dir / "espresso.pwo"
    if pwo.exists():
        _parse_pwo(pwo.read_text(encoding="utf-8", errors="replace"), result)
        # Robust band gap from the Kohn-Sham eigenvalues. Works even with
        # 'smearing' occupations (unlike QE's HOMO/LUMO print) and returns
        # 0.0 for a metal -- exactly what a U-scan needs to show gap opening.
        try:
            from ase.dft.bandgap import bandgap
            from ase.io import read as _read
            gap, _, _ = bandgap(_read(str(pwo)).calc, output=None)
            result.gap_ev = float(gap)
        except Exception as exc:  # eigenvalues unavailable -> leave as parsed
            result.notes.append(f"gap extraction skipped: {type(exc).__name__}")

    report.write_reports(
        result,
        atoms=atoms,
        title=title or label,
        description=description,
    )
    return result
