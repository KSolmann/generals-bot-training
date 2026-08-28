#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
venv_path="${1:-${repo_root}/.venv-cloud}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is missing; install/enable the VM's NVIDIA driver first." >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is missing." >&2
  exit 1
fi

echo "NVIDIA driver visible:"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

python3 -m venv "${venv_path}"
"${venv_path}/bin/python" -m pip install --upgrade pip setuptools wheel
"${venv_path}/bin/python" -m pip install \
  --requirement "${script_dir}/requirements-cuda12.txt"
"${venv_path}/bin/python" -m pip install --no-deps --editable "${repo_root}"

# Pip-installed JAX CUDA libraries should win without interference from a
# machine-wide CUDA toolkit.
env -u LD_LIBRARY_PATH \
  "${venv_path}/bin/python" "${script_dir}/verify_cuda.py"

echo
echo "Cloud CUDA environment ready: ${venv_path}"
echo "Use ${venv_path}/bin/python for cloud training only."
