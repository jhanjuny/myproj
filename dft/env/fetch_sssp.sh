#!/usr/bin/env bash
# Fetch the SSSP 1.3.0 PBE *efficiency* pseudopotential library into dft/pseudos/.
# Run inside WSL:  bash dft/env/fetch_sssp.sh
set -euo pipefail

# dft/ root = parent of this script's directory (env/)
DFT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$DFT_ROOT/pseudos"
REC=rcyfm-68h65   # Materials Cloud archive record for SSSP
mkdir -p "$DEST/SSSP_efficiency"
cd "$DEST"

fetch() {
  local f="$1"
  local u1="https://archive.materialscloud.org/records/$REC/files/$f?download=1"
  local u2="https://www.materialscloud.org/records/$REC/files/$f?download=1"
  if curl -fsSL -m 300 -o "$f" "$u1"; then echo "OK(archive): $f"
  elif curl -fsSL -m 300 -o "$f" "$u2"; then echo "OK(www): $f"
  else echo "FAIL: $f"; return 1; fi
}

echo "=== downloading SSSP 1.3.0 PBE efficiency ==="
fetch SSSP_1.3.0_PBE_efficiency.json
fetch SSSP_1.3.0_PBE_efficiency.tar.gz

echo "=== extracting ==="
tar -xzf SSSP_1.3.0_PBE_efficiency.tar.gz -C SSSP_efficiency
echo "UPF count: $(ls -1 SSSP_efficiency/*.UPF 2>/dev/null | wc -l)"
echo "=== done -> $DEST ==="
