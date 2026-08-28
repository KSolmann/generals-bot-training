# Generals Bot Training

Competition bot training code derived from the open-source Average Joe trainer
and adapted for the pinned `generals-bots` competition rules. This repository
contains the training code, required simulator, standalone inference runtime,
and one compact frozen reference opponent.

The current clean experiment starts from
`configs/competition_9m_abs25_selfplay_scratch.yaml`: self-play only, absolute
top-25% advantage selection, no symmetry augmentation, and no castle or magnet
shaping. Other files under `configs/` are retained as reproducible run presets
and historical templates; some refer to local checkpoints that are not bundled.

## What is included

- The required `generals` simulator and competition modifiers.
- The competition feature/local-convolution/factorized transformer.
- PPO self-play and optional frozen-opponent league training.
- Configurable signed or absolute top-advantage filtering.
- Castle-specialist training, exact symmetry augmentation, tactical
  verification, EMA checkpoints, and evaluation tools.
- One inference-only 3m castle reference model under `opponents/`. Its optimizer
  state is intentionally excluded.

Generated runs are written to `checkpoints/<run_name>/` and remain ignored by
Git.

## Installation

Python 3.11 or newer is required. For CPU use:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -c "import jax; print(jax.devices())"
```

Training this model on CPU is possible but not practical. GPU users should
install the JAX build appropriate for their own CUDA, ROCm, WSL, or other
accelerator setup before installing the project. No machine-specific ROCm
environment is bundled or assumed.

## Current clean self-play run

From the repository root:

```bash
python main.py --config configs/competition_9m_abs25_selfplay_scratch.yaml
```

The committed preset is hardware-neutral. Scale `num_envs`, `num_steps`, and
`minibatch_size` for the available accelerator. The paper-scale H100 experiment
used command-line overrides of 512 environments, rollout length 512, minibatch
size 1024, and one PPO epoch.

The default recipe uses one training device. League mode places only the
learner-controlled seat in the PPO buffer; current self-play or a frozen model
occupies the opposing seat. Frozen weights are introduced according to global
iteration, so a correct resume does not restart the league schedule.

Any config field can be overridden on the command line. For example:

```bash
python main.py \
  --config configs/competition_9m_abs25_selfplay_scratch.yaml \
  --num_envs 256 \
  --num_steps 256 \
  --minibatch_size 1024
```

In league mode, `num_steps * num_envs` must be divisible by
`minibatch_size`. The retained top-advantage sample count must also contain at
least one complete minibatch.

## Resuming

Regular numbered checkpoints contain the network and Adam state. EMA
checkpoints contain inference weights only. A safe resume supplies both and
restores the recorded global iteration and curriculum stage:

```bash
python main.py \
  --config configs/competition_v2_9m_league_50k.yaml \
  --run_name my_resumed_run \
  --init_checkpoint checkpoints/old_run/old_run_2500.eqx \
  --ema_checkpoint checkpoints/old_run/old_run_ema_2500.eqx \
  --iteration_offset 2500 \
  --curriculum_start_stage 2 \
  --num_iters 47500
```

Each checkpoint directory contains `resume_state.json`, which records the
latest complete regular/EMA pair, global iteration, and curriculum stage. The
loader refuses to silently reset Adam on a resumed run unless
`allow_fresh_optimizer_resume` is explicitly enabled.

## Frozen reference opponent

The only model artifact intentionally versioned with the repository is:

```text
opponents/3m_castle_28k
```

It contains a network-only `model.eqx` and the minimal architecture config
required to reconstruct it. Other checkpoints and opponents are local
training/evaluation artifacts and remain ignored by Git.

## Standalone export

Export a supported checkpoint to the JAX-free submission runtime with:

```bash
/usr/bin/python3 scripts/export_checkpoint.py \
  CHECKPOINT.eqx CONFIG.yaml agents/current_standalone/averagejoe_model.safetensors
```

The reusable `agents/current_standalone/` runtime requires NumPy, PyTorch, and
safetensors, but not JAX. Generated weights and submission ZIPs are ignored.

## CUDA cloud setup

The reproducible NVIDIA/CUDA environment bootstrap and verification workflow
are documented in `cloud/README.md`. Cloud training uses its isolated
`.venv-cloud`; it does not modify the local WSL/ROCm installation.

## Evaluation and diagrams

```bash
python evals/eval.py CHECKPOINT.eqx --config CONFIG.yaml --headless
python evals/eval_selfplay.py
```

Architecture and repository diagrams are in `diagrams/`. Local JSONL metrics
are written beside checkpoints. Weights & Biases logging is used only when a
token exists at `.secrets/wandb_token.txt`.

For a dependency-free live dashboard backed by the local JSONL log:

```bash
/usr/bin/python3 scripts/live_dashboard.py
```

Then open `http://127.0.0.1:8765`. Pass another `training.jsonl` as the first
argument to inspect a different run. The dashboard is read-only and does not
import JAX, so it can run alongside ROCm training without changing that
environment.

## Licensing

The bundled `generals-bots` code retains its upstream MIT license in
`GENERALS_BOTS_LICENSE`.
