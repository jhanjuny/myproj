"""qe_lab — a small, educational Quantum ESPRESSO + ASE toolkit.

Everything runs inside the WSL2 ``dft`` conda environment. The design goal is
transparency: each run records and explains every parameter it uses.
"""

from __future__ import annotations

from .runner import ScfResult, run_scf
from .pseudos import pseudo_info, pseudopotentials, recommended_cutoffs

__all__ = [
    "run_scf",
    "ScfResult",
    "pseudo_info",
    "pseudopotentials",
    "recommended_cutoffs",
]
