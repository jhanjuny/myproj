"""Environment and path discovery for the DFT lab.

All calculations run *inside* the WSL2 ``dft`` conda environment, so the
Quantum ESPRESSO binaries live next to the running Python interpreter
(``sys.prefix/bin``) and the pseudopotentials live in the repository.

This module is the single place that knows *where things are*, so the run
scripts never hard-code an absolute path.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository layout
# ---------------------------------------------------------------------------

# dft/qe_lab/paths.py  ->  parents[1] == dft/
DFT_ROOT = Path(__file__).resolve().parents[1]

PSEUDO_DIR = DFT_ROOT / "pseudos" / "SSSP_efficiency"
SSSP_JSON = DFT_ROOT / "pseudos" / "SSSP_1.3.0_PBE_efficiency.json"
MATERIALS_DIR = DFT_ROOT / "materials"


def scratch_dir(label: str) -> Path:
    """Fast, WSL-local scratch space for the QE ``outdir`` (wavefunctions).

    We keep the large binary scratch files (``*.wfc``, ``*.save``) out of the
    git repository and off the slow ``/mnt/d`` boundary by placing them under
    the Linux home directory instead.
    """
    base = Path.home() / "dft_scratch" / label
    base.mkdir(parents=True, exist_ok=True)
    return base


# ---------------------------------------------------------------------------
# Quantum ESPRESSO executables (found relative to the active interpreter)
# ---------------------------------------------------------------------------

def _bin(name: str) -> Path:
    """Locate an executable, preferring the current conda env's bin/."""
    candidate = Path(sys.prefix) / "bin" / name
    if candidate.exists():
        return candidate
    found = shutil.which(name)
    if found:
        return Path(found)
    raise FileNotFoundError(
        f"Could not find '{name}'. Are you running inside the WSL 'dft' env "
        f"(sys.prefix={sys.prefix})?"
    )


def pw_command(nprocs: int = 4, *, binary: str = "pw.x") -> str:
    """Build the pw.x launch command string for ase EspressoProfile.

    ASE splits this string with shlex and appends ``-in <inputfile>``.
    Environment variables (e.g. OMP_NUM_THREADS) must NOT be prefixed here;
    set them via os.environ in the runner instead.

    ``--bind-to none`` avoids Open MPI cpu-binding failures that occur inside
    WSL2, and ``--oversubscribe`` lets us request more MPI ranks than the
    slot count Open MPI infers, which is common under WSL.
    """
    pw = _bin(binary)
    if nprocs and nprocs > 1:
        mpirun = _bin("mpirun")
        return f"{mpirun} -np {nprocs} --bind-to none --oversubscribe {pw}"
    return str(pw)
