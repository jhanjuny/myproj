<#
.SYNOPSIS
  Run a DFT python script inside the WSL2 'dft' conda environment.

.DESCRIPTION
  All Quantum ESPRESSO calculations execute in WSL2 Ubuntu (Linux), not on
  native Windows. This launcher translates the repo path to a WSL path, then
  runs the script with the dft env's python. The QE binaries and pseudos are
  found automatically by qe_lab.

.EXAMPLE
  .\dft\run.ps1 dft\materials\00_si_bulk\run_si.py
  .\dft\run.ps1 dft\materials\00_si_bulk\run_si.py --kpts 10 --nprocs 6
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Script,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)
$ErrorActionPreference = "Stop"

# dft env python inside WSL (override with $env:DFT_PY if your path differs)
$dftPy = if ($env:DFT_PY) { $env:DFT_PY } else { "/home/user_esc/miniforge3/envs/dft/bin/python" }

# repo root = parent of the dft/ folder this launcher lives in
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$scriptPath = (Resolve-Path $Script).Path

$repoWsl = (wsl wslpath -a "$repoRoot").Trim()
$scriptWsl = (wsl wslpath -a "$scriptPath").Trim()
$extra = if ($ScriptArgs) { " " + ($ScriptArgs -join " ") } else { "" }

$cmd = "cd '$repoWsl' && '$dftPy' '$scriptWsl'$extra"
Write-Host "[dft] wsl: $cmd" -ForegroundColor Cyan
wsl -d Ubuntu -- bash -lc $cmd
