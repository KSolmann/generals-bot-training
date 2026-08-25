# Generals Bot Training

Competition bot training code derived from the open-source Average Joe trainer
and adapted for the pinned `generals-bots` competition rules. This repository
contains the training code, required simulator, and frozen opponents used by
the integrated league recipe.

The primary reproducible workflow is
`configs/competition_v2_9m_league_50k.yaml`. Other files under `configs/` are
retained as historical presets and templates; some refer to evaluation data or
old checkpoints that are not bundled.

## What is included

- The required `generals` simulator and competition modifiers.
- The competition feature/local-convolution/factorized transformer.
- PPO self-play and frozen-opponent league training.
- Signed top-25% advantage filtering for policy terms, with the critic trained
  on the complete rollout distribution.
- Castle-specialist training, exact symmetry augmentation, tactical
  verification, EMA checkpoints, and evaluation tools.
- Five inference-only frozen opponents under `opponents/`. Optimizer states are
  intentionally excluded.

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

## Integrated competition run

From the repository root:

```bash
python main.py --config configs/competition_v2_9m_league_50k.yaml
```

The YAML contains repository-relative paths to every required frozen opponent,
so it does not depend on a sibling `averagejoe_training` checkout. Paths remain
valid when the repository is cloned elsewhere.

The default recipe uses one training device. League mode places only the
learner-controlled seat in the PPO buffer; current self-play or a frozen model
occupies the opposing seat. Frozen weights are introduced according to global
iteration, so a correct resume does not restart the league schedule.

Any config field can be overridden on the command line. For example:

```bash
python main.py \
  --config configs/competition_v2_9m_league_50k.yaml \
  --num_envs 96 \
  --minibatch_size 768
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

## Frozen opponents

The integrated league and snapshot evaluations use:

```text
opponents/3m_drawfix_25k
opponents/3m_castle_28k
opponents/8m_10k
opponents/8m_15k
opponents/8m_16_5k_ema
```

Each directory contains a network-only `model.eqx` and the minimal architecture
config required to reconstruct it. These are training/evaluation assets, not
competition submission bundles.

## Evaluation and diagrams

```bash
python evals/eval.py CHECKPOINT.eqx --config CONFIG.yaml --headless
python evals/eval_selfplay.py
```

Architecture and repository diagrams are in `diagrams/`. Local JSONL metrics
are written beside checkpoints. Weights & Biases logging is used only when a
token exists at `.secrets/wandb_token.txt`.

## Licensing

The bundled `generals-bots` code retains its upstream MIT license in
`GENERALS_BOTS_LICENSE`.
