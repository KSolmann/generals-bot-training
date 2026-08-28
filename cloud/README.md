# CUDA cloud training environment

These files prepare a clean single-NVIDIA-GPU environment without changing the
local WSL/ROCm installation. They do not create, modify, or contact any Google
Cloud resources.

## Intended VM

- Linux x86-64, preferably Ubuntu 24.04 with Python 3.12
- One NVIDIA L4 or A100
- NVIDIA driver 525 or newer
- At least 32 GiB system RAM and 100 GiB persistent disk

CUDA and cuDNN come from JAX's pip wheels. Do not copy the local `.venv`, ROCm
plugin, or `/usr/local` Python packages to the VM. Do not set `LD_LIBRARY_PATH`;
it can override the CUDA libraries installed with JAX.

## Prepare the environment

From the repository root on the future VM:

```bash
chmod +x cloud/setup_cuda_env.sh
./cloud/setup_cuda_env.sh
```

This creates `.venv-cloud`, installs the pinned CUDA training dependencies, and
fails unless JAX completes a BF16 operation on exactly one CUDA GPU.

Re-run the verifier at any time with:

```bash
env -u LD_LIBRARY_PATH .venv-cloud/bin/python cloud/verify_cuda.py
```

## First benchmark

Transfer the repository plus one complete raw/EMA checkpoint pair and its saved
config. Keep all checkpoint paths identical relative to the repository root.
Never put `.secrets/wandb_token.txt` into a source archive; create it directly
on the VM with mode `600`.

The first benchmark must preserve the current 96 environments, minibatch 768,
and one visible GPU. Use a dedicated copied config with `num_iters: 200` and a
new `run_name`; do not point a smoke test at the production run directory.

After confirming checkpoint/EMA/Adam restoration, the actual cloud launch is:

```bash
env -u LD_LIBRARY_PATH .venv-cloud/bin/python main.py --config CONFIG.yaml
```

Record the first compilation separately. Estimate steady-state completion time
from iterations after compilation and evaluation:

```text
hours = median_iteration_seconds * remaining_iterations / 3600
```

Only after this apples-to-apples benchmark should `num_envs` or minibatch size
be changed.

## Before any long or Spot run

- Confirm raw and EMA checkpoints both load.
- Confirm W&B receives metrics.
- Store checkpoints on a persistent disk and copy them off-VM regularly.
- Add an independent automatic shutdown deadline.
- Ensure only one GPU is visible.
- Avoid multi-GPU execution for an existing lineage; it changes batch and
  optimizer behavior.
