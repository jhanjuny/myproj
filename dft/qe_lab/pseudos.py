"""Read the SSSP pseudopotential library metadata.

SSSP (Standard Solid State Pseudopotentials) ships a JSON file that, for every
element, records which UPF file to use and the *tested* plane-wave cutoffs.
Using those recommended cutoffs is exactly why we can trust a calculation
without re-deriving convergence from scratch every time -- and it is a great
teaching artifact: "why 30 Ry for Si? because the SSSP maintainers verified it."
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from .paths import PSEUDO_DIR, SSSP_JSON


@dataclass(frozen=True)
class PseudoInfo:
    symbol: str
    filename: str          # UPF file name inside pseudos/SSSP_efficiency/
    cutoff_wfc: float      # recommended ecutwfc [Ry] (wavefunction cutoff)
    cutoff_rho: float      # recommended ecutrho [Ry] (charge-density cutoff)
    library: str = ""      # which sub-library the pseudo comes from


@lru_cache(maxsize=1)
def _load() -> dict:
    with SSSP_JSON.open(encoding="utf-8") as handle:
        return json.load(handle)


def pseudo_info(symbol: str) -> PseudoInfo:
    data = _load()
    if symbol not in data:
        raise KeyError(f"Element '{symbol}' is not in the SSSP efficiency set.")
    entry = data[symbol]
    upf = PSEUDO_DIR / entry["filename"]
    if not upf.exists():
        raise FileNotFoundError(
            f"UPF for {symbol} listed as {entry['filename']} but not found in "
            f"{PSEUDO_DIR}. Re-run env/fetch_sssp.sh."
        )
    return PseudoInfo(
        symbol=symbol,
        filename=entry["filename"],
        cutoff_wfc=float(entry["cutoff_wfc"]),
        cutoff_rho=float(entry["cutoff_rho"]),
        library=str(entry.get("pseudopotential", "")),
    )


def pseudopotentials(symbols: list[str]) -> dict[str, str]:
    """Map {symbol: upf filename} for the ASE Espresso calculator."""
    return {s: pseudo_info(s).filename for s in dict.fromkeys(symbols)}


def recommended_cutoffs(symbols: list[str]) -> tuple[float, float, list[PseudoInfo]]:
    """Return (ecutwfc, ecutrho) for a compound.

    For a multi-element system the safe choice is the *maximum* of each
    element's recommended cutoff, because every species must be well described
    on the same plane-wave basis / FFT grid.
    """
    infos = [pseudo_info(s) for s in dict.fromkeys(symbols)]
    ecutwfc = max(i.cutoff_wfc for i in infos)
    ecutrho = max(i.cutoff_rho for i in infos)
    return ecutwfc, ecutrho, infos
