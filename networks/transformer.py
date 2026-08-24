import math

import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array

from generals.modifiers.build_castles import (
    BASE_COST,
    PROXIMITY_DECAY,
    PROXIMITY_PENALTY,
    PROXIMITY_RADIUS,
)
from networks.common import decode_action, encode_action, prepare_action_mask, normalize_observations


# ---- Helpers ----

def _to_bf16(tree):
    """Cast all float arrays in a pytree to bfloat16 for mixed-precision compute."""
    return jax.tree.map(
        lambda x: x.astype(jnp.bfloat16) if eqx.is_array(x) and jnp.issubdtype(x.dtype, jnp.floating) else x,
        tree,
    )


# ---- Transformer building blocks ----

class MultiHeadSelfAttention(eqx.Module):
    """Multi-head self-attention with Q, K, V projections."""
    q_proj: eqx.nn.Linear
    k_proj: eqx.nn.Linear
    v_proj: eqx.nn.Linear
    out_proj: eqx.nn.Linear
    n_head: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)

    def __init__(self, d_model: int, n_head: int, *, key):
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.q_proj = eqx.nn.Linear(d_model, d_model, key=k1)
        self.k_proj = eqx.nn.Linear(d_model, d_model, key=k2)
        self.v_proj = eqx.nn.Linear(d_model, d_model, key=k3)
        self.out_proj = eqx.nn.Linear(d_model, d_model, key=k4)

    def __call__(self, x):
        """x: (seq_len, d_model) -> (seq_len, d_model)"""
        seq_len = x.shape[0]
        q = jax.vmap(self.q_proj)(x).reshape(seq_len, self.n_head, self.head_dim)
        k = jax.vmap(self.k_proj)(x).reshape(seq_len, self.n_head, self.head_dim)
        v = jax.vmap(self.v_proj)(x).reshape(seq_len, self.n_head, self.head_dim)

        q = jnp.transpose(q, (1, 0, 2))
        k = jnp.transpose(k, (1, 0, 2))
        v = jnp.transpose(v, (1, 0, 2))

        scale = math.sqrt(self.head_dim)
        attn = jnp.matmul(q, jnp.transpose(k, (0, 2, 1))) / scale
        attn = jax.nn.softmax(attn.astype(jnp.float32), axis=-1).astype(q.dtype)

        out = jnp.matmul(attn, v)
        out = jnp.transpose(out, (1, 0, 2)).reshape(seq_len, -1)
        return jax.vmap(self.out_proj)(out)


class SelfAttentionLayer(eqx.Module):
    """Pre-norm transformer block: LN -> MHSA -> residual -> LN -> FFN -> residual."""
    norm1: eqx.nn.LayerNorm
    attn: MultiHeadSelfAttention
    norm2: eqx.nn.LayerNorm
    ff_linear1: eqx.nn.Linear
    ff_linear2: eqx.nn.Linear

    def __init__(self, d_model: int, n_head: int, ff_factor: int = 4, *, key):
        k1, k2, k3 = jax.random.split(key, 3)
        self.norm1 = eqx.nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_head, key=k1)
        self.norm2 = eqx.nn.LayerNorm(d_model)
        self.ff_linear1 = eqx.nn.Linear(d_model, ff_factor * d_model, key=k2)
        self.ff_linear2 = eqx.nn.Linear(ff_factor * d_model, d_model, key=k3)

    def __call__(self, x):
        """x: (seq_len, d_model) -> (seq_len, d_model)"""
        x = x + self.attn(jax.vmap(self.norm1)(x))
        h = jax.vmap(self.norm2)(x)
        h = jax.nn.silu(jax.vmap(self.ff_linear1)(h))
        h = jax.vmap(self.ff_linear2)(h)
        x = x + h
        return x


# ---- Temporal encoder ----

class TemporalEncoder(eqx.Module):
    """Encode opponent stat time-series into 2 summary tokens via separate MLPs.

    Input: (2, temporal_window) — opponent army and land count histories.
    Output: (2, embed_dim) — one summary token per channel.

    Each channel (army, land) has its own independent MLP.
    """
    army_l1: eqx.nn.Linear    # temporal_window -> hidden
    army_l2: eqx.nn.Linear    # hidden -> embed_dim
    land_l1: eqx.nn.Linear    # temporal_window -> hidden
    land_l2: eqx.nn.Linear    # hidden -> embed_dim

    def __init__(self, embed_dim: int, temporal_window: int = 512, hidden: int = 1024, *, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.army_l1 = eqx.nn.Linear(temporal_window, hidden, key=k1)
        self.army_l2 = eqx.nn.Linear(hidden, embed_dim, key=k2)
        self.land_l1 = eqx.nn.Linear(temporal_window, hidden, key=k3)
        self.land_l2 = eqx.nn.Linear(hidden, embed_dim, key=k4)

    def __call__(self, temporal_data):
        """Encode temporal opponent stats into 2 summary tokens.

        Args:
            temporal_data: (2, temporal_window) — [army_history, land_history]

        Returns:
            (2, embed_dim) — army summary token and land summary token
        """
        army_hist = temporal_data[0] / 50.0   # (temporal_window,)
        land_hist = temporal_data[1] / 50.0   # (temporal_window,)
        army_token = self.army_l2(jax.nn.silu(self.army_l1(army_hist)))  # (embed_dim,)
        land_token = self.land_l2(jax.nn.silu(self.land_l1(land_hist)))  # (embed_dim,)
        return jnp.stack([army_token, land_token])  # (2, embed_dim)


# ---- History transformer (with temporal encoder) ----

_TEMPORAL_WINDOW = 512
_TEMPORAL_HIDDEN = 512

class HistoryTransformer(eqx.Module):
    """Transformer policy-value network with temporal opponent stat encoding.

    Encodes opponent army/land count
    time series into 2 summary tokens via TemporalEncoder MLPs. These tokens
    are prepended to the sequence alongside the value token.

    Single-sample, vmappable.
    """
    embedder: eqx.nn.Linear
    value_token: Array
    pos_encoding: Array
    transformer_layers: list
    norm_out: eqx.nn.LayerNorm
    policy_head: eqx.nn.Linear
    value_head: eqx.nn.Linear
    temporal_encoder: TemporalEncoder
    temporal_type_embed: Array
    bin_centers: Array
    grid_size: int = eqx.field(static=True)
    pad_to: int = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    n_channels: int = eqx.field(static=True)
    use_bf16: bool = eqx.field(static=True)
    num_bins: int = eqx.field(static=True)
    temporal_window: int = eqx.field(static=True)

    def __init__(
        self,
        grid_size: int = 24,
        pad_to: int = None,
        history_size: int = 7,
        patch_size: int = 1,
        depth: int = 6,
        embed_dim: int = 256,
        n_head: int = 8,
        ff_factor: int = 4,
        use_bf16: bool = False,
        value_loss: str = "mse",
        num_bins: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        *,
        key,
    ):
        temporal_window = _TEMPORAL_WINDOW
        temporal_hidden = _TEMPORAL_HIDDEN

        self.grid_size = grid_size
        self.pad_to = pad_to if pad_to is not None else grid_size
        self.patch_size = patch_size
        self.n_channels = 24 + 2 * history_size
        self.use_bf16 = use_bf16
        self.temporal_window = temporal_window

        assert self.pad_to % patch_size == 0, \
            f"pad_to ({self.pad_to}) must be divisible by patch_size ({patch_size})"

        keys = jax.random.split(key, depth + 7)

        patch_dim = self.n_channels * patch_size * patch_size
        self.embedder = eqx.nn.Linear(patch_dim, embed_dim, key=keys[0])

        n_patches = (self.pad_to // patch_size) ** 2
        n_temporal_tokens = 2  # army + land
        n_tokens = n_patches + 1 + n_temporal_tokens  # patches + value + temporal
        self.value_token = jax.random.normal(keys[1], (1, embed_dim)) * 0.02
        self.pos_encoding = jax.random.truncated_normal(
            keys[2], -2.0, 2.0, (n_tokens, embed_dim)
        ) * 0.1

        self.transformer_layers = [
            SelfAttentionLayer(embed_dim, n_head, ff_factor, key=keys[3 + i])
            for i in range(depth)
        ]

        self.norm_out = eqx.nn.LayerNorm(embed_dim)
        self.policy_head = eqx.nn.Linear(embed_dim, 10 * patch_size * patch_size, key=keys[3 + depth])

        # Value head: scalar (MSE) or categorical bins (CE)
        self.num_bins = num_bins if value_loss == "ce" else 0
        if self.num_bins > 0:
            self.value_head = eqx.nn.Linear(embed_dim, num_bins, key=keys[3 + depth + 1])
            self.bin_centers = jnp.linspace(v_min, v_max, num_bins)
        else:
            self.value_head = eqx.nn.Linear(embed_dim, 1, key=keys[3 + depth + 1])
            self.bin_centers = jnp.zeros(0)

        # Temporal encoder + type embedding
        self.temporal_encoder = TemporalEncoder(embed_dim, temporal_window=temporal_window, hidden=temporal_hidden, key=keys[3 + depth + 2])
        self.temporal_type_embed = jax.random.normal(keys[3 + depth + 3], (2, embed_dim)) * 0.02


    def _encode(self, obs, temporal_data, mask=None):
        """Run the shared observation trunk and return value/board tokens."""
        p = self.pad_to
        M = self.patch_size
        gp = p // M  # grid of patches
        obs_norm = normalize_observations(obs)

        # Mixed precision: cast params and activations to bfloat16
        net = _to_bf16(self) if self.use_bf16 else self
        if self.use_bf16:
            obs_norm = obs_norm.astype(jnp.bfloat16)
            temporal_data = temporal_data.astype(jnp.bfloat16)

        spatial_features = self._spatial_features(net, obs_norm, mask)

        # Patchify: (C, p, p) -> (n_patches, C*M*M)
        feature_channels = spatial_features.shape[0]
        x = spatial_features.reshape(feature_channels, gp, M, gp, M)
        x = x.transpose(1, 3, 0, 2, 4).reshape(gp * gp, -1)

        # Embed each patch token
        x = jax.vmap(net.embedder)(x)  # (n_patches, embed_dim)

        # Temporal tokens from opponent stat history (+ type embedding)
        temporal_tokens = net.temporal_encoder(temporal_data) + net.temporal_type_embed

        # Token sequence: [VALUE, TEMPORAL_ARMY, TEMPORAL_LAND, PATCH_0, ..., PATCH_N]
        x = jnp.concatenate([net.value_token, temporal_tokens, x], axis=0)
        x = x + net.pos_encoding

        for layer in net.transformer_layers:
            x = layer(x)
        x = jax.vmap(net.norm_out)(x)

        value_embedding = x[0]
        patch_embeddings = x[3:]  # skip value + 2 temporal tokens
        return net, value_embedding, patch_embeddings

    def _spatial_features(self, net, obs_norm, mask):
        """Legacy identity stem; newer architectures can add local processing."""
        del net, mask
        return obs_norm

    def _forward(self, obs, mask, temporal_data, allow_pass=True):
        """Shared forward trunk -> (flat masked action logits, value, value_aux).

        value_aux is the (num_bins,) logits for CE loss, or the scalar value for MSE.
        """
        p = self.pad_to
        M = self.patch_size
        gp = p // M
        mask_prep = prepare_action_mask(
            mask, p, allow_pass=allow_pass)  # float32, contains -1e9
        net, value_embedding, patch_embeddings = self._encode(
            obs, temporal_data, mask)

        # Value head
        value_raw = net.value_head(value_embedding)
        if self.use_bf16:
            value_raw = value_raw.astype(jnp.float32)
        if self.num_bins > 0:
            value = jnp.sum(jax.nn.softmax(value_raw) * self.bin_centers)
            value_aux = value_raw  # (num_bins,) logits for CE loss
        else:
            value = value_raw[0]
            value_aux = value  # scalar for MSE loss

        # Policy head: per-patch logits, then unpatchify to (10, p, p)
        patch_logits = jax.vmap(net.policy_head)(patch_embeddings)
        if self.use_bf16:
            patch_logits = patch_logits.astype(jnp.float32)
        action_logits = patch_logits.reshape(gp, gp, 10, M, M)
        action_logits = action_logits.transpose(2, 0, 3, 1, 4).reshape(10, p, p)
        action_logits = action_logits + mask_prep
        return action_logits.reshape(-1), value, value_aux

    def __call__(self, obs, mask, temporal_data, key, action=None, allow_pass=True):
        """Forward pass on a single sample (vmappable).

        Returns (action, value, logprob, entropy, value_aux, p_dist).
        """
        logits, value, value_aux = self._forward(obs, mask, temporal_data, allow_pass=allow_pass)

        if action is None:
            idx = jax.random.categorical(key, logits)
            action = decode_action(idx, self.pad_to)
        else:
            idx = encode_action(action, self.pad_to)

        lp = jax.nn.log_softmax(logits)
        logprob = lp[idx.astype(jnp.int32)]
        p_dist = jax.nn.softmax(logits)
        entropy = -jnp.sum(p_dist * lp)

        return action, value, logprob, entropy, value_aux, p_dist


class FactorizedPolicyHead(eqx.Module):
    """Hierarchical source/mode/pass policy projections."""

    source: eqx.nn.Linear
    mode: eqx.nn.Linear
    pass_action: eqx.nn.Linear

    def __init__(self, embed_dim: int, patch_size: int, *, key):
        source_key, mode_key, pass_key = jax.random.split(key, 3)
        cells_per_patch = patch_size * patch_size
        self.source = eqx.nn.Linear(
            embed_dim, cells_per_patch, key=source_key)
        # Four full moves, four half moves, and build. Pass is global.
        self.mode = eqx.nn.Linear(
            embed_dim, 9 * cells_per_patch, key=mode_key)
        self.pass_action = eqx.nn.Linear(embed_dim, 1, key=pass_key)


def _unpatch_policy(values, channels, grid_patches, patch_size):
    """(patches, channels*M*M) -> (channels, padded_h, padded_w)."""
    values = values.reshape(
        grid_patches, grid_patches, channels, patch_size, patch_size)
    return values.transpose(2, 0, 3, 1, 4).reshape(
        channels,
        grid_patches * patch_size,
        grid_patches * patch_size,
    )


def factorized_action_log_probs(
    source_logits,
    mode_logits,
    pass_logit,
    mask_penalties,
):
    """Build the exact flat action distribution from hierarchical factors.

    Sources are selected independently of how many legal modes they happen to
    have. Conditional on a source, the second factor chooses one of four full
    moves, four half moves, or build. Pass is a single global source choice.
    The output retains the legacy flat ordering used by checkpoints, PPO,
    magnets, and the competition action protocol.
    """
    nonpass_penalties = jnp.concatenate(
        [mask_penalties[:8], mask_penalties[9:10]], axis=0)
    source_is_legal = jnp.any(nonpass_penalties == 0.0, axis=0)
    source_penalties = jnp.where(source_is_legal, 0.0, -1e9)

    source_choices = jnp.concatenate([
        jnp.reshape(pass_logit + mask_penalties[8, 0, 0], (1,)),
        (source_logits + source_penalties).reshape(-1),
    ])
    source_log_probs = jax.nn.log_softmax(
        source_choices.astype(jnp.float32))
    mode_log_probs = jax.nn.log_softmax(
        (mode_logits + nonpass_penalties).astype(jnp.float32), axis=0)
    joint_nonpass = (
        mode_log_probs + source_log_probs[1:].reshape(source_logits.shape)[None]
    )

    pass_plane = jnp.full_like(source_logits, -1e9, dtype=jnp.float32)
    pass_plane = pass_plane.at[0, 0].set(source_log_probs[0])
    return jnp.concatenate(
        [joint_nonpass[:8], pass_plane[None], joint_nonpass[8:9]],
        axis=0,
    ).reshape(-1)


class FactorizedHistoryTransformer(HistoryTransformer):
    """History transformer with a hierarchical source/mode/pass policy."""

    def __init__(
        self,
        grid_size: int = 24,
        pad_to: int = None,
        history_size: int = 7,
        patch_size: int = 1,
        depth: int = 6,
        embed_dim: int = 256,
        n_head: int = 8,
        ff_factor: int = 4,
        use_bf16: bool = False,
        value_loss: str = "mse",
        num_bins: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        *,
        key,
    ):
        trunk_key, policy_key = jax.random.split(key)
        super().__init__(
            grid_size=grid_size,
            pad_to=pad_to,
            history_size=history_size,
            patch_size=patch_size,
            depth=depth,
            embed_dim=embed_dim,
            n_head=n_head,
            ff_factor=ff_factor,
            use_bf16=use_bf16,
            value_loss=value_loss,
            num_bins=num_bins,
            v_min=v_min,
            v_max=v_max,
            key=trunk_key,
        )
        self.policy_head = FactorizedPolicyHead(
            embed_dim, patch_size, key=policy_key)

    def _forward(self, obs, mask, temporal_data, allow_pass=True):
        p = self.pad_to
        M = self.patch_size
        gp = p // M
        mask_penalties = prepare_action_mask(
            mask, p, allow_pass=allow_pass)
        net, value_embedding, patch_embeddings = self._encode(
            obs, temporal_data, mask)

        value_raw = net.value_head(value_embedding)
        if self.use_bf16:
            value_raw = value_raw.astype(jnp.float32)
        if self.num_bins > 0:
            value = jnp.sum(jax.nn.softmax(value_raw) * self.bin_centers)
            value_aux = value_raw
        else:
            value = value_raw[0]
            value_aux = value

        patch_sources = jax.vmap(net.policy_head.source)(patch_embeddings)
        patch_modes = jax.vmap(net.policy_head.mode)(patch_embeddings)
        source_logits = _unpatch_policy(patch_sources, 1, gp, M)[0]
        mode_logits = _unpatch_policy(patch_modes, 9, gp, M)
        pass_logit = net.policy_head.pass_action(value_embedding)[0]
        action_log_probs = factorized_action_log_probs(
            source_logits,
            mode_logits,
            pass_logit,
            mask_penalties,
        )
        return action_log_probs, value, value_aux


class LocalConvStem(eqx.Module):
    """Efficient residual local mixer for board observations."""

    input_projection: eqx.nn.Conv2d
    depthwise: eqx.nn.Conv2d
    norm: eqx.nn.GroupNorm
    channel_mixer: eqx.nn.Conv2d
    conv_dim: int = eqx.field(static=True)

    def __init__(self, in_channels: int, conv_dim: int, *, key):
        input_key, depthwise_key, mixer_key = jax.random.split(key, 3)
        self.conv_dim = conv_dim
        self.input_projection = eqx.nn.Conv2d(
            in_channels, conv_dim, 1, key=input_key)
        self.depthwise = eqx.nn.Conv2d(
            conv_dim,
            conv_dim,
            3,
            padding=1,
            groups=conv_dim,
            key=depthwise_key,
        )
        group_count = max(
            group for group in range(1, min(16, conv_dim) + 1)
            if conv_dim % group == 0
        )
        self.norm = eqx.nn.GroupNorm(group_count, conv_dim)
        self.channel_mixer = eqx.nn.Conv2d(
            conv_dim, conv_dim, 1, key=mixer_key)

    def __call__(self, obs):
        residual = jax.nn.silu(self.input_projection(obs))
        local = self.depthwise(residual)
        local = jax.nn.silu(self.norm(local))
        local = self.channel_mixer(local)
        return jax.nn.silu(residual + local)


class ConvFactorizedHistoryTransformer(FactorizedHistoryTransformer):
    """Factorized transformer preceded by a lightweight local conv stem."""

    local_stem: LocalConvStem
    conv_dim: int = eqx.field(static=True)

    def __init__(
        self,
        grid_size: int = 24,
        pad_to: int = None,
        history_size: int = 7,
        patch_size: int = 1,
        depth: int = 6,
        embed_dim: int = 256,
        n_head: int = 8,
        ff_factor: int = 4,
        conv_dim: int = 128,
        use_bf16: bool = False,
        value_loss: str = "mse",
        num_bins: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        *,
        key,
    ):
        base_key, stem_key, embed_key = jax.random.split(key, 3)
        super().__init__(
            grid_size=grid_size,
            pad_to=pad_to,
            history_size=history_size,
            patch_size=patch_size,
            depth=depth,
            embed_dim=embed_dim,
            n_head=n_head,
            ff_factor=ff_factor,
            use_bf16=use_bf16,
            value_loss=value_loss,
            num_bins=num_bins,
            v_min=v_min,
            v_max=v_max,
            key=base_key,
        )
        self.conv_dim = conv_dim
        self.local_stem = LocalConvStem(
            self.n_channels, conv_dim, key=stem_key)
        self.embedder = eqx.nn.Linear(
            conv_dim * patch_size * patch_size,
            embed_dim,
            key=embed_key,
        )

    def _spatial_features(self, net, obs_norm, mask):
        del mask
        return net.local_stem(obs_norm)


def _four_neighbor_max(values):
    padded = jnp.pad(values, 1)
    height, width = values.shape
    return jnp.maximum.reduce(jnp.stack([
        padded[0:height, 1:width + 1],
        padded[2:height + 2, 1:width + 1],
        padded[1:height + 1, 0:width],
        padded[1:height + 1, 2:width + 2],
    ]))


def _known_castle_price(obs_norm):
    """Approximate live build price from remembered owned structures."""
    owned = obs_norm[10] > 0.5
    structures = owned & ((obs_norm[6] > 0.5) | (obs_norm[7] > 0.5))
    structures = structures.astype(jnp.float32)
    height, width = structures.shape
    radius = PROXIMITY_RADIUS
    padded = jnp.pad(structures, radius)
    cost = jnp.full((height, width), BASE_COST, dtype=jnp.float32)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            surcharge = (
                PROXIMITY_PENALTY
                - PROXIMITY_DECAY * (abs(dr) + abs(dc))
            )
            if surcharge > 0:
                cost = cost + surcharge * padded[
                    radius + dr:radius + dr + height,
                    radius + dc:radius + dc + width,
                ]
    return jnp.log1p(cost) / 6.0


def engineered_board_features(obs_norm, action_mask):
    """Competition-relevant derived planes for the V2 spatial stem.

    Inputs use the legacy normalized observation so frozen opponents retain
    their exact adapter. The features expose quantities that otherwise require
    several transformer layers to reconstruct from raw planes.
    """
    height, width = obs_norm.shape[1:]
    mask_h, mask_w = action_mask.shape[:2]
    padded_mask = jnp.pad(
        action_mask,
        ((0, height - mask_h), (0, width - mask_w), (0, 0)),
        constant_values=False,
    )

    friendly_army = obs_norm[1] * 50.0
    visible_enemy_army = obs_norm[2] * 50.0
    owned = obs_norm[10]
    opponent = obs_norm[11]
    mountains = obs_norm[8]
    passable_nonowned = (1.0 - owned) * (1.0 - mountains)

    log_friendly = jnp.log1p(friendly_army) / 6.0
    log_enemy = jnp.log1p(visible_enemy_army) / 6.0
    movable_surplus = jnp.maximum(friendly_army - 1.0, 0.0) / 50.0
    local_army_balance = (
        (friendly_army - visible_enemy_army)
        / jnp.maximum(friendly_army + visible_enemy_army, 1.0)
    )
    mobility = padded_mask[..., :4].sum(axis=-1).astype(jnp.float32) / 4.0
    build_legal = padded_mask[..., 4].astype(jnp.float32)
    frontier = owned * (_four_neighbor_max(passable_nonowned) > 0.5)
    enemy_adjacent = owned * (_four_neighbor_max(opponent) > 0.5)

    # normalize_observations divides raw timestep by 50.
    deathtouch_active = jnp.broadcast_to(
        obs_norm[14, 0, 0] >= 16.0, (height, width)).astype(jnp.float32)
    production_angle = 2.0 * jnp.pi * obs_norm[15]

    return jnp.stack([
        log_friendly,
        log_enemy,
        movable_surplus,
        local_army_balance,
        mobility,
        build_legal,
        frontier,
        enemy_adjacent,
        deathtouch_active,
        jnp.sin(production_angle),
        jnp.cos(production_angle),
        _known_castle_price(obs_norm),
    ])


class FeatureConvFactorizedHistoryTransformer(
    ConvFactorizedHistoryTransformer
):
    """Conv-factorized policy with explicit competition feature planes."""

    engineered_channels: int = eqx.field(static=True)
    tactical_verification: bool = eqx.field(static=True)

    def __init__(
        self,
        grid_size: int = 24,
        pad_to: int = None,
        history_size: int = 7,
        patch_size: int = 1,
        depth: int = 6,
        embed_dim: int = 256,
        n_head: int = 8,
        ff_factor: int = 4,
        conv_dim: int = 128,
        use_bf16: bool = False,
        value_loss: str = "mse",
        num_bins: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        tactical_verification: bool = False,
        *,
        key,
    ):
        base_key, feature_stem_key = jax.random.split(key)
        super().__init__(
            grid_size=grid_size,
            pad_to=pad_to,
            history_size=history_size,
            patch_size=patch_size,
            depth=depth,
            embed_dim=embed_dim,
            n_head=n_head,
            ff_factor=ff_factor,
            conv_dim=conv_dim,
            use_bf16=use_bf16,
            value_loss=value_loss,
            num_bins=num_bins,
            v_min=v_min,
            v_max=v_max,
            key=base_key,
        )
        self.engineered_channels = 12
        self.tactical_verification = tactical_verification
        self.local_stem = LocalConvStem(
            self.n_channels + self.engineered_channels,
            conv_dim,
            key=feature_stem_key,
        )

    def _spatial_features(self, net, obs_norm, mask):
        features = engineered_board_features(obs_norm, mask).astype(
            obs_norm.dtype)
        return net.local_stem(jnp.concatenate([obs_norm, features], axis=0))


def _destination_planes(values):
    """At each source cell, gather destination values for U/D/L/R."""
    return jnp.stack([
        jnp.pad(values, ((1, 0), (0, 0)))[:-1],
        jnp.pad(values, ((0, 1), (0, 0)))[1:],
        jnp.pad(values, ((0, 0), (1, 0)))[:, :-1],
        jnp.pad(values, ((0, 0), (0, 1)))[:, 1:],
    ])


def tactical_verified_action(logits, obs, mask, pad_to):
    """Override greedy choice only for an exact visible general win.

    Before deathtouch, the moving army must strictly beat the visible general
    stack, matching the engine capture rule. From turn 800, any legal move that
    executes onto the enemy general is a win. Fogged remembered generals are
    excluded because their current ownership/army is not known.
    """
    height, width = obs.shape[-2:]
    mask_h, mask_w = mask.shape[:2]
    padded_mask = jnp.pad(
        mask,
        ((0, height - mask_h), (0, width - mask_w), (0, 0)),
        constant_values=False,
    )
    enemy_general = (
        (obs[6] > 0.5) & (obs[11] > 0.5)
    ).astype(jnp.float32)
    destination_is_general = _destination_planes(enemy_general) > 0.5
    destination_army = _destination_planes(obs[2])
    source_army = obs[1]
    full_army = jnp.maximum(source_army - 1.0, 0.0)
    half_army = jnp.floor(source_army / 2.0)
    moving_armies = jnp.concatenate([
        jnp.broadcast_to(full_army, (4, height, width)),
        jnp.broadcast_to(half_army, (4, height, width)),
    ])
    targets = jnp.concatenate(
        [destination_is_general, destination_is_general])
    defenders = jnp.concatenate([destination_army, destination_army])
    legal_moves = jnp.concatenate([
        jnp.transpose(padded_mask[..., :4], (2, 0, 1)),
        jnp.transpose(padded_mask[..., :4], (2, 0, 1)),
    ])
    deathtouch_active = obs[14, 0, 0] >= 800.0
    winning_moves = (
        legal_moves
        & targets
        & (deathtouch_active | (moving_armies > defenders))
    )
    forced = jnp.zeros((10, height, width), dtype=jnp.bool_)
    forced = forced.at[:8].set(winning_moves)

    shaped_logits = logits.reshape(10, pad_to, pad_to)
    winning_index = jnp.argmax(
        jnp.where(forced, shaped_logits, -jnp.inf).reshape(-1))
    ordinary_index = jnp.argmax(logits)
    chosen_index = jnp.where(jnp.any(winning_moves), winning_index, ordinary_index)
    return decode_action(chosen_index, pad_to)


# ---- Shared greedy/sample functions ----

def greedy_action_transformer(network, obs, mask, temporal_data):
    """Select action greedily (argmax) for the transformer policy-value network."""
    logits, _, _ = network._forward(obs, mask, temporal_data)
    if getattr(network, "tactical_verification", False):
        return tactical_verified_action(
            logits, obs, mask, network.pad_to)
    return decode_action(jnp.argmax(logits), network.pad_to)
