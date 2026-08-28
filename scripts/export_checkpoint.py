"""Export a supported AverageJoe transformer checkpoint for the standalone bot.

Usage:
    python scripts/export_checkpoint.py CHECKPOINT.eqx CONFIG.yaml OUTPUT.safetensors
"""
import argparse
import sys
from pathlib import Path

import jax
import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from evals.agent import Agent  # noqa: E402


def _linear(tensors, prefix, layer):
    tensors[f"{prefix}.weight"] = np.asarray(layer.weight, dtype=np.float32)
    tensors[f"{prefix}.bias"] = np.asarray(layer.bias, dtype=np.float32)


def _conv(tensors, prefix, layer):
    tensors[f"{prefix}.weight"] = np.asarray(layer.weight, dtype=np.float32)
    if layer.bias is not None:
        tensors[f"{prefix}.bias"] = np.asarray(layer.bias, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    cfg = Config.from_yaml(str(args.config))
    supported = {
        "history_transformer",
        "feature_conv_factorized_history_transformer",
    }
    if cfg.network not in supported:
        parser.error(
            f"standalone export supports {sorted(supported)}, got {cfg.network!r}")
    net = Agent.from_config(str(args.checkpoint), cfg).network

    tensors = {
        "config": np.asarray([
            cfg.pad_to, cfg.patch_size, cfg.depth, cfg.embed_dim, cfg.n_head,
            cfg.ff_factor, 1 if cfg.use_bf16 else 0,
            1 if cfg.network == "feature_conv_factorized_history_transformer" else 0,
            getattr(cfg, "conv_dim", 0),
            1 if getattr(cfg, "tactical_verification", False) else 0,
        ], dtype=np.int32),
        "value_token": np.asarray(net.value_token, dtype=np.float32),
        "pos_encoding": np.asarray(net.pos_encoding, dtype=np.float32),
        "temporal_type_embed": np.asarray(net.temporal_type_embed, dtype=np.float32),
    }
    _linear(tensors, "embedder", net.embedder)
    if cfg.network == "history_transformer":
        _linear(tensors, "policy_head", net.policy_head)
    else:
        _linear(tensors, "policy.source", net.policy_head.source)
        _linear(tensors, "policy.mode", net.policy_head.mode)
        _linear(tensors, "policy.pass", net.policy_head.pass_action)
        _conv(tensors, "stem.input", net.local_stem.input_projection)
        _conv(tensors, "stem.depthwise", net.local_stem.depthwise)
        tensors["stem.norm.weight"] = np.asarray(net.local_stem.norm.weight, dtype=np.float32)
        tensors["stem.norm.bias"] = np.asarray(net.local_stem.norm.bias, dtype=np.float32)
        _conv(tensors, "stem.mixer", net.local_stem.channel_mixer)
    for name in ("army_l1", "army_l2", "land_l1", "land_l2"):
        _linear(tensors, f"temporal.{name}", getattr(net.temporal_encoder, name))
    for i, layer in enumerate(net.transformer_layers):
        for norm_name in ("norm1", "norm2"):
            norm = getattr(layer, norm_name)
            tensors[f"layers.{i}.{norm_name}.weight"] = np.asarray(norm.weight, dtype=np.float32)
            tensors[f"layers.{i}.{norm_name}.bias"] = np.asarray(norm.bias, dtype=np.float32)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            _linear(tensors, f"layers.{i}.attn.{name}", getattr(layer.attn, name))
        _linear(tensors, f"layers.{i}.ff1", layer.ff_linear1)
        _linear(tensors, f"layers.{i}.ff2", layer.ff_linear2)

    # Value tensors are unnecessary for greedy play. Keeping the standalone
    # artifact policy-only saves space and avoids coupling it to MSE vs CE.
    tensors["norm_out.weight"] = np.asarray(net.norm_out.weight, dtype=np.float32)
    tensors["norm_out.bias"] = np.asarray(net.norm_out.bias, dtype=np.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output))
    size_mb = args.output.stat().st_size / (1024 * 1024)
    count = sum(x.size for x in tensors.values())
    print(f"exported {len(tensors)} tensors ({count:,} values, {size_mb:.1f} MiB) to {args.output}")


if __name__ == "__main__":
    main()
