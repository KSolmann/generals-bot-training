# Competition fork baseline

This directory is the isolated development line for the competition trainer
and agent.
At baseline creation, the pre-V2 training tree was the sibling directory:

```text
../averagejoe_training
```

## Baseline provenance

- Created: 2026-08-24
- Source: the active, stopped-run `averagejoe_training` working tree
- The source repository had no commits, so critical source hashes were recorded
  instead of claiming a Git revision.
- Checkpoints, artifacts, exported agents, caches, nested repositories, and
  virtual environments were deliberately not copied.

Critical files matched their source byte-for-byte when this baseline was made:

| File | SHA-256 |
| --- | --- |
| `config.py` | `23dd943e55cbba45aff1df717d368ff8172d8a66f531bceb06107d02e7a351e4` |
| `main.py` | `aff6f74e2d2ee47cb7e1862a1a787218efd2f2c4df43d80fd798f9f13353d44a` |
| `networks/common.py` | `2b9d1b313afa56b62be357592d854fa2351bf196a43efa295722096c8e760858` |
| `networks/castle_mask.py` | `b7264d4a98454bcefbcf149a2726dc87d914474f5653fa011b56f4722a2fe915` |
| `networks/transformer.py` | `1fe4dc7c70bc787b98d243d62e844b7e988c76db48d089a0793a65f8a7171efe` |
| `train/ppo.py` | `95b316e61e45c69c26da615db7b54fff9d84f33b985b23743fee30524be0bc8f` |
| `train/rollout_selfplay.py` | `c3c6e6695dbe14008d7ff75608882fdfc11c67b9720bd26f95ea6b0058a825e9` |

## Historical runtime environment

At baseline creation, the development environment contained JAX/JAXlib 0.10.2,
Equinox 0.13.8, Optax 0.2.8, NumPy 2.4.6, ruamel.yaml 0.19.1, and safetensors
0.8.0. This is provenance, not a requirement to reproduce that machine's ROCm
or WSL setup. See `README.md` for portable installation instructions.

## Legacy checkpoints

The original full legacy checkpoint collection was kept outside this
repository under:

```text
../averagejoe_training/checkpoints
```

The five legacy models required by the integrated competition workflow are now bundled
as inference-only weights under `opponents/`. Other historical checkpoints are
not required. New runs write only beneath this repository's ignored
`checkpoints/` directory.

## Baseline validation

The following checks passed before the baseline commit:

- All copied Python sources compiled successfully with bytecode directed to
  `/tmp`, leaving the source tree clean.
- `config`, `main`, network, and PPO modules imported with the established
  environment.
- The legacy `competition_8m_castle_specialist_25500_250.eqx` checkpoint loaded
  as an 8,563,930-parameter, `pad_to=21` agent.
- The latest stopped-run EMA checkpoint at iteration 1500 completed an
  observation-augmentation and greedy-inference pass in competition mode.

Validation was forced onto JAX's CPU backend so it could not disturb the ROCm
device. The established environment does not include `pytest`, so no package
was installed and the upstream pytest suite was not run at baseline creation.
