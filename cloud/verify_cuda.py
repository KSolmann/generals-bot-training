#!/usr/bin/env python3
"""Fail fast unless the cloud environment has exactly one working CUDA GPU."""

from __future__ import annotations

import argparse
import time

import equinox
import jax
import jax.numpy as jnp
import optax


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-multiple",
        action="store_true",
        help="permit multiple visible GPUs (not recommended for lineage resumes)",
    )
    args = parser.parse_args()

    devices = jax.devices()
    if not devices or devices[0].platform != "gpu":
        raise SystemExit(f"CUDA verification failed: JAX devices are {devices!r}")
    if len(devices) != 1 and not args.allow_multiple:
        raise SystemExit(
            "Expected exactly one visible GPU to preserve learner semantics; "
            f"found {len(devices)}: {devices!r}"
        )

    # Exercise compilation, BF16 tensor operations, and synchronization. This
    # catches CPU fallback and most driver/runtime mismatches before training.
    size = 2048
    x = jnp.ones((size, size), dtype=jnp.bfloat16)
    started = time.perf_counter()
    result = jax.jit(lambda a: a @ a)(x).block_until_ready()
    elapsed = time.perf_counter() - started
    expected = float(size)
    observed = float(result[0, 0])
    if observed != expected:
        raise SystemExit(
            f"BF16 verification failed: expected {expected}, got {observed}")

    print(f"JAX: {jax.__version__}")
    print(f"Equinox: {equinox.__version__}")
    print(f"Optax: {optax.__version__}")
    print(f"Devices: {devices}")
    print(f"BF16 2048x2048 compile+matmul: {elapsed:.3f}s")
    print("CUDA verification passed")


if __name__ == "__main__":
    main()
