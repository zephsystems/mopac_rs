#!/usr/bin/env bash
# Reproducible v0.2.1 benchmark & figure pipeline (CPU-only safe, 8 threads by default).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THREADS="${RAYON_NUM_THREADS:-8}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/4] Campaign 1A parity check vs. OpenMOPAC (if installed)"
if command -v mopac >/dev/null 2>&1; then
  PYTHONPATH="${REPO_ROOT}/python" "${PYTHON_BIN}" "${REPO_ROOT}/scripts/check_stop_gate.py"
else
  echo "  Skipping OpenMOPAC check ('mopac' not found in PATH)."
fi

echo "[2/4] Large-protein SP2 crossover parity & scaling (S4_Ala90 & S5_Ala180)"
RAYON_NUM_THREADS="${THREADS}" RUSTFLAGS="-C target-cpu=native" \
  cargo test --release --manifest-path "${REPO_ROOT}/Cargo.toml" \
  -p mopac_core --features versor --test sp2_crossover_parity -- --include-ignored --nocapture

echo "[3/4] Asp-His proton transfer BOMD smoke run (PM6-D3H4 true D3-zero)"
PYTHONPATH="${REPO_ROOT}/python" "${PYTHON_BIN}" "${REPO_ROOT}/scripts/run_pdb_bomd.py" \
  --input "${REPO_ROOT}/benchmarks/gromacs_vs_quantum/proton_transfer/asp_his_em.pdb" \
  --charge 0 --method PM6 --dispersion PM6-D3H4 --solvation vac \
  --ensemble nvt_csvr --temp-k 300 --steps 600 --dt-fs 0.5 \
  --extrapolation xl3 --record-every 2 --threads "${THREADS}" \
  --out-dir "${REPO_ROOT}/benchmarks/v021_reproduction/out_asp_his"

echo "[4/4] Regenerate benchmark diagrams from measured data files"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/generate_v021_figures.py"
echo "Done."
