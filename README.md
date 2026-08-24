<div align="center">

# Average Joe

**The first superhuman [generals.io](https://generals.io) bot, trained from scratch with self-play reinforcement learning.**

*“Its ability to flow army in complex situations is phenomenal.”*

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white&style=flat-square)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-5e35b1?style=flat-square)](https://github.com/jax-ml/jax)
[![Equinox](https://img.shields.io/badge/Equinox-d8973c?style=flat-square)](https://github.com/patrick-kidger/equinox)
[![generals.io rank #1](https://img.shields.io/badge/generals.io-%231%20on%20ladder-e23a3a?style=flat-square)](https://generals.io/profiles/Average%20Joe)

<p align="center">
  <img src="generals/assets/images/game1.webp" width="250" alt="Self-play game 1" />
  <img src="generals/assets/images/game2.webp" width="250" alt="Self-play game 2" />
  <img src="generals/assets/images/game3.webp" width="250" alt="Self-play game 3" />
</p>

</div>

---

Average Joe is a bot for [generals.io](https://generals.io) — a real-time, fog-of-war
strategy game — that taught itself to play at a **superhuman** level, from zero, through
millions of games against itself.

- 🏆 **Superhuman, from scratch** — trained purely by self-play; it never sees a human game.
- 🔥 **Blazing-fast simulator** — runs on [**generals-bots**](https://github.com/strakam/generals-bots), a fully-vectorized JAX environment.
- 🔁 **Fully reproducible** — one config and one command reproduce the released agent end to end.
- 🛠️ **Powered by [JAX](https://github.com/jax-ml/jax) + [Equinox](https://github.com/patrick-kidger/equinox)** — a small, pure-functional, JIT-compiled training loop.

## 📊 Results

In its first **1,000 ranked games** on the [generals.io](https://generals.io) 1v1 ladder, Average Joe won **81.5%** and finished as the **#1-rated player** — ahead of the strongest human and well clear of the prior AI state of the art.

<p align="center">
  <img src="assets/leaderboard.png" width="780" alt="generals.io 1v1 leaderboard: Average Joe leads on OpenSkill rating" />
</p>

## 🎮 Watch it play

Average Joe competes on the [generals.io](https://generals.io) 1v1 ladder — watch its live games and replays:

- [Average Joe](https://generals.io/profiles/Average%20Joe)
- [L_7d_gae90_30k_ema](https://generals.io/profiles/L_7d_gae90_30k_ema)

## 🧠 Architecture

<p align="center">
  <img src="assets/architecture.png" width="820" alt="Average Joe network architecture" />
</p>

The board — plus a short history of each player's army and land — is encoded as tokens and
run through a small transformer with two heads: one picks the move, the other estimates who
is winning.

- **Policy–value transformer** — pre-norm self-attention over board + temporal tokens; emits per-cell move logits and a distributional (HL-Gauss) value. &nbsp;·&nbsp; `networks/transformer.py`
- **PPO with self-play or a frozen-opponent league** — GAE, role-specific policy/critic sampling, EMA weights for evaluation. &nbsp;·&nbsp; `train/ppo.py`
- **Optional factorized policy** — `factorized_history_transformer` chooses a source (or pass), then a legal move/split/build mode. It preserves the flat competition action protocol without giving cells with more legal directions extra source probability.
- **Optional local board stem** — `conv_factorized_history_transformer` adds an efficient pointwise/depthwise/pointwise residual mixer before patching. At `conv_dim: 128`, the former 8.56M architecture is 8.87M parameters rather than paying for dense 3×3 convolutions.
- **Optional competition features** — `feature_conv_factorized_history_transformer` derives mobility, build legality/cost, frontier contact, visible threat, production phase, deathtouch phase, and stable army-scale planes inside the learner. Historical opponents keep their original 38-channel adapter.
- **Exact symmetry augmentation** — `symmetry_augmentation: true` applies a random D4 board transform during rollout, transforms masks/directions/builds with it, and inverts sampled actions before `env.step`. PPO therefore stores the matching transformed action and old log-probability instead of using an invalid post-hoc rotation.
- **Conservative tactical verification** — `tactical_verification: true` changes greedy inference only when a legal move is an exact win on a currently visible enemy general (including the turn-800 deathtouch rule). It does not veto sacrifices or impose a hand-written material policy.

## 📦 Install

Requires Python ≥ 3.11 and a [JAX](https://docs.jax.dev/en/latest/installation.html) build
for your accelerator (CPU/GPU/TPU).

```bash
pip install -e .
```

The required parts of [`generals-bots`](https://github.com/strakam/generals-bots) are bundled
in this repository as the `generals` package, so `pip install -e .` installs the training
code and environment together. The bundled code retains its upstream MIT license in
`GENERALS_BOTS_LICENSE`.

## Released EMA checkpoints

The repository includes the latest EMA weights for these runs:

- `checkpoints/competition_3m_magnet_20k/competition_3m_magnet_20k_ema.eqx`
- `checkpoints/competition_distance_magnet_continue_5000/competition_distance_magnet_continue_5000_ema.eqx`

Intermediate and non-EMA `.eqx` checkpoints are intentionally excluded.

## 🚀 Train

```bash
python main.py --config configs/custom/L_7d_gae90.yaml
```

The integrated V2 competition run is:

```bash
python main.py --config configs/competition_v2_9m_league_50k.yaml
```

`L_7d_gae90` is the config behind the released agent. Checkpoints (a regular and an EMA copy)
are written to `checkpoints/<run_name>/`, alongside the exact config that produced them. Any
`Config` field can be overridden on the CLI, e.g. `--num_envs 256`. `configs/` also holds
map-size presets (`S` / `M` / `L` / `default`).

### Frozen-opponent league (V2)

League mode keeps the normal `main.py` workflow while training the learner against a
weighted mixture of its current policy and frozen checkpoints. Only the learner's seat is
placed in the PPO buffer; frozen opponents are inference-only. Half of the environment
lanes use each player position, and an opponent is selected for a configurable block of
iterations to avoid mixing incompatible model shapes inside a batch.

Add this to a training YAML:

```yaml
league_enabled: true
league_self_play_weight: 0.40
league_opponent_switch_every: 10
league_frozen_warmup_iters: 2000
league_frozen_ramp_iters: 5000
league_opponents:
  - name: strong_3m
    checkpoint: ../snapshots/strong_3m.eqx
    config: ../snapshots/strong_3m_config.yaml
    weight: 0.25
  - name: strong_8m
    checkpoint: ../snapshots/strong_8m.eqx
    config: ../snapshots/strong_8m_config.yaml
    weight: 0.35
```

Checkpoint and config paths are resolved relative to the YAML file. Different transformer
sizes can share a league as long as they use the same external board size and action
protocol. Set `league_enabled: false` (or omit the league fields) for ordinary two-seat
self-play. Warmup uses current-self only; the ramp then scales frozen weights smoothly to
the target mixture. Both use global iteration numbers, so resuming does not restart them.

## 🕹️ Evaluate / play

```bash
python evals/eval.py                                       # vs a random opponent (pygame)
python evals/eval_selfplay.py                              # the agent vs itself
```

## 📈 Logging (optional)

Training logs to [Weights & Biases](https://wandb.ai) when a token is present at
`.secrets/wandb_token.txt`; otherwise it runs console-only.
