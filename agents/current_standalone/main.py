"""Standalone NumPy runtime for the AverageJoe V2 competition policy."""
import math
import os
import sys

# Prevent a BLAS backend from creating extra worker threads in the one-core bot sandbox.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


TYPE_FOG, TYPE_PLAIN, TYPE_MOUNTAIN, TYPE_CASTLE, TYPE_GENERAL, TYPE_STRUCT_FOG = range(6)
OWNER_NEUTRAL, OWNER_ME, OWNER_OPP = 0, 1, 2
DIRECTIONS = np.asarray([[-1, 0], [1, 0], [0, -1], [0, 1]], np.int32)
TEMPORAL_WINDOW = 512
HISTORY_SIZE = 7


def read_grid(stream, height):
    return [[int(x) for x in stream.readline().split()] for _ in range(height)]


def max_pool3(x):
    padded = np.pad(x, 1)
    return np.maximum.reduce([
        padded[dr:dr + x.shape[0], dc:dc + x.shape[1]]
        for dr in range(3) for dc in range(3)
    ])


def castle_price(types, owners):
    structures = ((types == TYPE_GENERAL) | (types == TYPE_CASTLE)) & (owners == OWNER_ME)
    height, width = types.shape
    padded = np.pad(structures.astype(np.int32), 6)
    cost = np.full((height, width), 35, np.int32)
    for dr in range(-6, 7):
        for dc in range(-6, 7):
            surcharge = 14 - 2 * (abs(dr) + abs(dc))
            if surcharge > 0:
                cost += surcharge * padded[6 + dr:6 + dr + height, 6 + dc:6 + dc + width]
    return cost


def raw_observation_and_mask(turn, my_land, my_army, opp_land, opp_army,
                             types, owners, armies):
    height, width = types.shape
    fog = types == TYPE_FOG
    struct_fog = types == TYPE_STRUCT_FOG
    mountains = types == TYPE_MOUNTAIN
    generals = types == TYPE_GENERAL
    castles = types == TYPE_CASTLE
    owned = owners == OWNER_ME
    opponents = owners == OWNER_OPP
    neutral = (owners == OWNER_NEUTRAL) & ~fog & ~struct_fog & ~mountains
    build = owned & ~generals & ~castles & ~mountains & (armies >= castle_price(types, owners))
    movable = owned & (armies > 1)
    move = np.zeros((height, width, 4), bool)
    for direction, (dr, dc) in enumerate(DIRECTIONS):
        dest_ok = np.ones((height, width), bool)
        if dr == -1:
            dest_ok[0] = False
            dest_ok[1:] &= ~mountains[:-1]
        elif dr == 1:
            dest_ok[-1] = False
            dest_ok[:-1] &= ~mountains[1:]
        elif dc == -1:
            dest_ok[:, 0] = False
            dest_ok[:, 1:] &= ~mountains[:, :-1]
        else:
            dest_ok[:, -1] = False
            dest_ok[:, :-1] &= ~mountains[:, 1:]
        move[..., direction] = movable & dest_ok
    scalar = lambda value: np.full((height, width), value, np.float32)
    obs = np.stack([
        armies, generals, castles, mountains, neutral, owned, opponents, fog, struct_fog,
        scalar(my_land), scalar(my_army), scalar(opp_land), scalar(opp_army), scalar(turn),
    ]).astype(np.float32)
    return obs, np.concatenate([move, build[..., None]], axis=-1)


class ObservationState:
    def __init__(self, pad_to):
        shape = (pad_to, pad_to)
        self.army_stack = np.zeros((HISTORY_SIZE,) + shape, np.float32)
        self.enemy_stack = np.zeros((HISTORY_SIZE,) + shape, np.float32)
        self.last_army = np.zeros(shape, np.float32)
        self.last_enemy_army = np.zeros(shape, np.float32)
        self.castles = np.zeros(shape, bool)
        self.generals = np.zeros(shape, bool)
        self.mountains = np.zeros(shape, bool)
        self.seen = np.zeros(shape, bool)
        self.enemy_seen = np.zeros(shape, bool)
        self.last_enemy_seen = np.zeros(shape, np.float32)
        self.enemy_age = np.zeros(shape, np.float32)
        self.opp_army_history = np.zeros(TEMPORAL_WINDOW, np.float32)
        self.opp_land_history = np.zeros(TEMPORAL_WINDOW, np.float32)

    def augment(self, raw):
        p = self.last_army.shape[0]
        height, width = raw.shape[1:]
        obs = np.pad(raw, ((0, 0), (0, p - height), (0, p - width)))
        pad_mask = (np.arange(p)[:, None] >= height) | (np.arange(p)[None, :] >= width)
        visible = max_pool3(obs[5]) > 0
        seen_pad_mountains = self.mountains | (pad_mask & visible)
        obs[3] = np.where(pad_mask & seen_pad_mountains, 1.0, obs[3])
        obs[8] = np.where(pad_mask & ~seen_pad_mountains, 1.0, obs[8])
        for channel in (9, 10, 11, 12, 13):
            obs[channel] = np.where(pad_mask, obs[channel, 0, 0], obs[channel])
        current_army = obs[0] * obs[5]
        current_enemy = obs[0] * obs[6]
        self.army_stack = np.concatenate([(current_army - self.last_army)[None], self.army_stack[:-1]])
        self.enemy_stack = np.concatenate([(current_enemy - self.last_enemy_army)[None], self.enemy_stack[:-1]])
        self.seen |= max_pool3(obs[5]) > 0
        self.enemy_seen |= max_pool3(obs[6]) > 0
        self.castles |= obs[2] > 0
        self.generals |= obs[1] > 0
        self.mountains |= (obs[3] > 0) | seen_pad_mountains
        self.last_enemy_seen = np.where(current_enemy > 0, current_enemy, self.last_enemy_seen)
        self.enemy_age = np.where(current_enemy > 0, 0.0, self.enemy_age + 1.0)
        self.opp_army_history = np.roll(self.opp_army_history, -1)
        self.opp_land_history = np.roll(self.opp_land_history, -1)
        self.opp_army_history[-1] = obs[12, 0, 0]
        self.opp_land_history[-1] = obs[11, 0, 0]
        coords_x = np.broadcast_to(np.arange(p, dtype=np.float32)[None] / (p - 1), (p, p))
        coords_y = np.broadcast_to(np.arange(p, dtype=np.float32)[:, None] / (p - 1), (p, p))
        channels = np.stack([
            obs[0], current_army, current_enemy, obs[0] * obs[4], self.seen, self.enemy_seen,
            self.generals, self.castles, self.mountains, obs[4], obs[5], obs[6], obs[7], obs[8],
            obs[13], (obs[13] % 50) / 50, obs[9], obs[10], obs[11], obs[12],
            self.last_enemy_seen, np.log1p(self.enemy_age) / 5, coords_x, coords_y,
        ]).astype(np.float32)
        self.last_army = current_army
        self.last_enemy_army = current_enemy
        temporal = np.stack([self.opp_army_history, self.opp_land_history])
        return np.concatenate([channels, self.army_stack, self.enemy_stack]), temporal


def linear(x, weight, bias):
    return x @ weight.T + bias


def silu(x):
    return x / (1.0 + np.exp(-x))


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(x, axis=-1):
    maximum = np.max(x, axis=axis, keepdims=True)
    shifted = x - maximum
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def layer_norm(x, weight, bias):
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.mean(np.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + 1e-5) * weight + bias


def four_neighbor_max(values):
    padded = np.pad(values, 1)
    h, w = values.shape
    return np.maximum.reduce([
        padded[:h, 1:w + 1], padded[2:h + 2, 1:w + 1],
        padded[1:h + 1, :w], padded[1:h + 1, 2:w + 2],
    ])


def known_castle_price(obs):
    structures = ((obs[10] > .5) & ((obs[6] > .5) | (obs[7] > .5))).astype(np.float32)
    h, w = structures.shape
    padded = np.pad(structures, 6)
    cost = np.full((h, w), 35.0, np.float32)
    for dr in range(-6, 7):
        for dc in range(-6, 7):
            surcharge = 14 - 2 * (abs(dr) + abs(dc))
            if surcharge > 0:
                cost += surcharge * padded[6 + dr:6 + dr + h, 6 + dc:6 + dc + w]
    return np.log1p(cost) / 6.0


def engineered_features(obs, mask):
    h, w = obs.shape[1:]
    padded_mask = np.pad(mask, ((0, h - mask.shape[0]), (0, w - mask.shape[1]), (0, 0)))
    friendly, enemy = obs[1] * 50.0, obs[2] * 50.0
    owned, opponent, mountains = obs[10], obs[11], obs[8]
    passable_nonowned = (1.0 - owned) * (1.0 - mountains)
    angle = 2.0 * np.pi * obs[15]
    return np.stack([
        np.log1p(friendly) / 6.0, np.log1p(enemy) / 6.0,
        np.maximum(friendly - 1.0, 0.0) / 50.0,
        (friendly - enemy) / np.maximum(friendly + enemy, 1.0),
        padded_mask[..., :4].sum(-1).astype(np.float32) / 4.0,
        padded_mask[..., 4].astype(np.float32),
        owned * (four_neighbor_max(passable_nonowned) > .5),
        owned * (four_neighbor_max(opponent) > .5),
        np.full((h, w), obs[14, 0, 0] >= 16.0, np.float32),
        np.sin(angle), np.cos(angle), known_castle_price(obs),
    ]).astype(np.float32)


def pointwise_conv(x, weight, bias):
    out = np.tensordot(weight[:, :, 0, 0], x, axes=(1, 0))
    return out + bias.reshape(-1, 1, 1)


def depthwise_conv3(x, weight, bias):
    c, h, w = x.shape
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros_like(x)
    kernel = weight[:, 0]
    for r in range(3):
        for col in range(3):
            out += kernel[:, r, col, None, None] * padded[:, r:r + h, col:col + w]
    return out + bias.reshape(-1, 1, 1)


def group_norm(x, weight, bias, groups=16):
    grouped = x.reshape(groups, -1)
    mean = grouped.mean(axis=1, keepdims=True)
    var = np.square(grouped - mean).mean(axis=1, keepdims=True)
    normalized = ((grouped - mean) / np.sqrt(var + 1e-5)).reshape(x.shape)
    return normalized * weight[:, None, None] + bias[:, None, None]


class NumpyNetwork:
    def __init__(self, path):
        self.w = load_file(path)
        config = self.w.pop("config").tolist()
        if len(config) < 10 or config[7] != 1:
            raise ValueError("weights are not a feature-conv-factorized V2 export")
        (self.pad_to, self.patch_size, self.depth, self.embed_dim, self.n_head,
         self.ff_factor, _bf16, _architecture, self.conv_dim, tactical) = config
        self.tactical = bool(tactical)

    def normalize(self, obs):
        obs = obs.copy()
        army_channels = [0, 1, 2, 3, 17, 19, 20] + list(range(24, obs.shape[0]))
        obs[army_channels] /= 50.0
        obs[14] /= 50.0
        obs[[16, 18]] /= 50.0
        return obs

    def stem(self, obs):
        w = self.w
        residual = silu(pointwise_conv(obs, w["stem.input.weight"], w["stem.input.bias"]))
        local = depthwise_conv3(residual, w["stem.depthwise.weight"], w["stem.depthwise.bias"])
        local = silu(group_norm(local, w["stem.norm.weight"], w["stem.norm.bias"]))
        local = pointwise_conv(local, w["stem.mixer.weight"], w["stem.mixer.bias"])
        return silu(residual + local)

    def forward(self, obs, mask):
        w, p, patch = self.w, self.pad_to, self.patch_size
        temporal = obs[1]
        board = self.normalize(obs[0])
        board = np.concatenate([board, engineered_features(board, mask)])
        board = self.stem(board)
        gp = p // patch
        x = board.reshape(board.shape[0], gp, patch, gp, patch)
        x = x.transpose(1, 3, 0, 2, 4).reshape(gp * gp, -1)
        x = linear(x, w["embedder.weight"], w["embedder.bias"])

        def temporal_token(prefix, history):
            h = silu(linear(history / 50.0, w[f"temporal.{prefix}_l1.weight"], w[f"temporal.{prefix}_l1.bias"]))
            return linear(h, w[f"temporal.{prefix}_l2.weight"], w[f"temporal.{prefix}_l2.bias"])
        temporal_tokens = np.stack([
            temporal_token("army", temporal[0]), temporal_token("land", temporal[1])
        ]) + w["temporal_type_embed"]
        x = np.concatenate([w["value_token"], temporal_tokens, x]) + w["pos_encoding"]
        head_dim = self.embed_dim // self.n_head
        for index in range(self.depth):
            prefix = f"layers.{index}"
            n = layer_norm(x, w[f"{prefix}.norm1.weight"], w[f"{prefix}.norm1.bias"])
            q = linear(n, w[f"{prefix}.attn.q_proj.weight"], w[f"{prefix}.attn.q_proj.bias"])
            k = linear(n, w[f"{prefix}.attn.k_proj.weight"], w[f"{prefix}.attn.k_proj.bias"])
            v = linear(n, w[f"{prefix}.attn.v_proj.weight"], w[f"{prefix}.attn.v_proj.bias"])
            q = q.reshape(-1, self.n_head, head_dim).transpose(1, 0, 2)
            k = k.reshape(-1, self.n_head, head_dim).transpose(1, 0, 2)
            v = v.reshape(-1, self.n_head, head_dim).transpose(1, 0, 2)
            attention = softmax(q @ k.transpose(0, 2, 1) / math.sqrt(head_dim), axis=-1)
            attended = (attention @ v).transpose(1, 0, 2).reshape(x.shape)
            x += linear(attended, w[f"{prefix}.attn.out_proj.weight"], w[f"{prefix}.attn.out_proj.bias"])
            n = layer_norm(x, w[f"{prefix}.norm2.weight"], w[f"{prefix}.norm2.bias"])
            x += linear(silu(linear(n, w[f"{prefix}.ff1.weight"], w[f"{prefix}.ff1.bias"])),
                        w[f"{prefix}.ff2.weight"], w[f"{prefix}.ff2.bias"])
        x = layer_norm(x, w["norm_out.weight"], w["norm_out.bias"])
        value_embedding, patches = x[0], x[3:]
        patch_sources = linear(patches, w["policy.source.weight"], w["policy.source.bias"])
        patch_modes = linear(patches, w["policy.mode.weight"], w["policy.mode.bias"])
        sources = patch_sources.reshape(gp, gp, 1, patch, patch).transpose(2, 0, 3, 1, 4).reshape(p, p)
        modes = patch_modes.reshape(gp, gp, 9, patch, patch).transpose(2, 0, 3, 1, 4).reshape(9, p, p)
        pass_logit = linear(value_embedding, w["policy.pass.weight"], w["policy.pass.bias"])[0]
        penalties = self.mask_penalties(mask)
        nonpass_penalties = np.concatenate([penalties[:8], penalties[9:10]])
        source_penalties = np.where(np.any(nonpass_penalties == 0.0, axis=0), 0.0, -1e9)
        source_lp = log_softmax(np.concatenate([[pass_logit + penalties[8, 0, 0]],
                                                (sources + source_penalties).ravel()]))
        mode_lp = log_softmax(modes + nonpass_penalties, axis=0)
        joint = mode_lp + source_lp[1:].reshape(p, p)[None]
        pass_plane = np.full((p, p), -1e9, np.float32)
        pass_plane[0, 0] = source_lp[0]
        return np.concatenate([joint[:8], pass_plane[None], joint[8:9]]).reshape(-1)

    def mask_penalties(self, mask):
        p = self.pad_to
        invalid = 1 - mask.transpose(2, 0, 1).astype(np.float32)
        invalid = np.pad(invalid, ((0, 0), (0, p - mask.shape[0]), (0, p - mask.shape[1])), constant_values=1)
        pass_mask = np.ones((1, p, p), np.float32)
        pass_mask[0, 0, 0] = 0
        return np.concatenate([invalid[:4], invalid[:4], pass_mask, invalid[4:5]]) * -1e9

    def action(self, augmented, mask, temporal):
        logits = self.forward((augmented, temporal), mask)
        idx = self.tactical_index(logits, augmented, mask) if self.tactical else int(np.argmax(logits))
        cells = self.pad_to * self.pad_to
        encoded_direction, position = divmod(idx, cells)
        row, col = divmod(position, self.pad_to)
        is_pass, is_build = encoded_direction == 8, encoded_direction == 9
        is_half = 4 <= encoded_direction < 8
        direction = 0 if is_pass or is_build else encoded_direction - 4 if is_half else encoded_direction
        return (1 if is_pass else 2 if is_build else 0, row, col, direction, int(is_half))

    def tactical_index(self, logits, obs, mask):
        p = self.pad_to
        padded_mask = np.pad(mask, ((0, p - mask.shape[0]), (0, p - mask.shape[1]), (0, 0)))
        enemy_general = ((obs[6] > .5) & (obs[11] > .5)).astype(np.float32)
        padded = np.pad(enemy_general, 1)
        targets = np.stack([padded[:p, 1:p+1], padded[2:p+2, 1:p+1],
                            padded[1:p+1, :p], padded[1:p+1, 2:p+2]]) > .5
        enemy_army = np.pad(obs[2], 1)
        defenders = np.stack([enemy_army[:p, 1:p+1], enemy_army[2:p+2, 1:p+1],
                              enemy_army[1:p+1, :p], enemy_army[1:p+1, 2:p+2]])
        full, half = np.maximum(obs[1] - 1, 0), np.floor(obs[1] / 2)
        moving = np.concatenate([np.broadcast_to(full, (4, p, p)), np.broadcast_to(half, (4, p, p))])
        targets = np.concatenate([targets, targets])
        defenders = np.concatenate([defenders, defenders])
        legal = np.concatenate([padded_mask[..., :4].transpose(2, 0, 1)] * 2)
        wins = legal & targets & ((obs[14, 0, 0] >= 800) | (moving > defenders))
        if not wins.any():
            return int(np.argmax(logits))
        forced = np.zeros((10, p, p), bool)
        forced[:8] = wins
        return int(np.argmax(np.where(forced, logits.reshape(10, p, p), -np.inf)))


class Network:
    """Optimized one-core PyTorch implementation of the exported policy."""
    def __init__(self, path):
        arrays = load_file(path)
        config = arrays.pop("config").tolist()
        if len(config) < 10 or config[7] != 1:
            raise ValueError("weights are not a feature-conv-factorized V2 export")
        (self.pad_to, self.patch_size, self.depth, self.embed_dim, self.n_head,
         self.ff_factor, use_bf16, _architecture, self.conv_dim, tactical) = config
        self.dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.tactical = bool(tactical)
        self.w = {
            name: torch.from_numpy(value.copy()).to(self.dtype)
            for name, value in arrays.items()
        }

    @staticmethod
    def linear(x, weight, bias):
        return F.linear(x, weight, bias)

    @staticmethod
    def layer_norm(x, weight, bias):
        return F.layer_norm(x, (x.shape[-1],), weight, bias, 1e-5)

    def stem(self, board):
        w = self.w
        x = board.unsqueeze(0)
        residual = F.silu(F.conv2d(x, w["stem.input.weight"], w["stem.input.bias"].reshape(-1)))
        local = F.conv2d(residual, w["stem.depthwise.weight"],
                         w["stem.depthwise.bias"].reshape(-1), padding=1, groups=self.conv_dim)
        local = F.silu(F.group_norm(local, 16, w["stem.norm.weight"], w["stem.norm.bias"], 1e-5))
        local = F.conv2d(local, w["stem.mixer.weight"], w["stem.mixer.bias"].reshape(-1))
        return F.silu(residual + local)[0]

    def mask_penalties(self, mask):
        p = self.pad_to
        invalid = 1 - mask.permute(2, 0, 1).float()
        invalid = F.pad(invalid, (0, p - mask.shape[1], 0, p - mask.shape[0]), value=1)
        pass_mask = torch.ones((1, p, p))
        pass_mask[0, 0, 0] = 0
        return torch.cat([invalid[:4], invalid[:4], pass_mask, invalid[4:5]]) * -1e9

    @torch.inference_mode()
    def forward(self, obs_and_temporal, mask_array):
        obs_array, temporal_array = obs_and_temporal
        # Feature construction is tiny and exactly mirrors the training NumPy adapter.
        board_array = obs_array.copy()
        army_channels = [0, 1, 2, 3, 17, 19, 20] + list(range(24, board_array.shape[0]))
        board_array[army_channels] /= 50.0
        board_array[14] /= 50.0
        board_array[[16, 18]] /= 50.0
        features = engineered_features(board_array, mask_array)
        board = torch.from_numpy(np.concatenate([board_array, features]).astype(np.float32)).to(self.dtype)
        temporal = torch.from_numpy(temporal_array.astype(np.float32, copy=False)).to(self.dtype)
        mask = torch.from_numpy(mask_array)
        w, p, patch = self.w, self.pad_to, self.patch_size
        board = self.stem(board)
        gp = p // patch
        x = board.reshape(board.shape[0], gp, patch, gp, patch)
        x = x.permute(1, 3, 0, 2, 4).reshape(gp * gp, -1)
        x = self.linear(x, w["embedder.weight"], w["embedder.bias"])

        def temporal_token(prefix, history):
            h = F.silu(self.linear(history / 50.0, w[f"temporal.{prefix}_l1.weight"],
                                   w[f"temporal.{prefix}_l1.bias"]))
            return self.linear(h, w[f"temporal.{prefix}_l2.weight"], w[f"temporal.{prefix}_l2.bias"])
        temporal_tokens = torch.stack([
            temporal_token("army", temporal[0]), temporal_token("land", temporal[1])
        ]) + w["temporal_type_embed"]
        x = torch.cat([w["value_token"], temporal_tokens, x]) + w["pos_encoding"]
        head_dim = self.embed_dim // self.n_head
        for index in range(self.depth):
            prefix = f"layers.{index}"
            n = self.layer_norm(x, w[f"{prefix}.norm1.weight"], w[f"{prefix}.norm1.bias"])
            q = self.linear(n, w[f"{prefix}.attn.q_proj.weight"], w[f"{prefix}.attn.q_proj.bias"])
            k = self.linear(n, w[f"{prefix}.attn.k_proj.weight"], w[f"{prefix}.attn.k_proj.bias"])
            v = self.linear(n, w[f"{prefix}.attn.v_proj.weight"], w[f"{prefix}.attn.v_proj.bias"])
            q = q.reshape(-1, self.n_head, head_dim).permute(1, 0, 2)
            k = k.reshape(-1, self.n_head, head_dim).permute(1, 0, 2)
            v = v.reshape(-1, self.n_head, head_dim).permute(1, 0, 2)
            attention = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(head_dim), dim=-1)
            attended = (attention @ v).permute(1, 0, 2).reshape(x.shape)
            x += self.linear(attended, w[f"{prefix}.attn.out_proj.weight"], w[f"{prefix}.attn.out_proj.bias"])
            n = self.layer_norm(x, w[f"{prefix}.norm2.weight"], w[f"{prefix}.norm2.bias"])
            x += self.linear(F.silu(self.linear(n, w[f"{prefix}.ff1.weight"], w[f"{prefix}.ff1.bias"])),
                             w[f"{prefix}.ff2.weight"], w[f"{prefix}.ff2.bias"])
        x = self.layer_norm(x, w["norm_out.weight"], w["norm_out.bias"])
        value_embedding, patches = x[0], x[3:]
        patch_sources = self.linear(patches, w["policy.source.weight"], w["policy.source.bias"])
        patch_modes = self.linear(patches, w["policy.mode.weight"], w["policy.mode.bias"])
        sources = patch_sources.reshape(gp, gp, 1, patch, patch).permute(2, 0, 3, 1, 4).reshape(p, p)
        modes = patch_modes.reshape(gp, gp, 9, patch, patch).permute(2, 0, 3, 1, 4).reshape(9, p, p)
        pass_logit = self.linear(value_embedding, w["policy.pass.weight"], w["policy.pass.bias"])[0]
        penalties = self.mask_penalties(mask)
        nonpass_penalties = torch.cat([penalties[:8], penalties[9:10]])
        source_penalties = torch.where(torch.any(nonpass_penalties == 0, dim=0), 0.0, -1e9)
        source_lp = torch.log_softmax(torch.cat([(pass_logit + penalties[8, 0, 0]).reshape(1),
                                                 (sources + source_penalties).ravel()]), dim=0)
        mode_lp = torch.log_softmax(modes + nonpass_penalties, dim=0)
        joint = mode_lp + source_lp[1:].reshape(p, p).unsqueeze(0)
        pass_plane = torch.full((p, p), -1e9)
        pass_plane[0, 0] = source_lp[0]
        return torch.cat([joint[:8], pass_plane.unsqueeze(0), joint[8:9]]).reshape(-1).numpy()

    def action(self, augmented, mask, temporal):
        logits = self.forward((augmented, temporal), mask)
        idx = self.tactical_index(logits, augmented, mask) if self.tactical else int(np.argmax(logits))
        cells = self.pad_to * self.pad_to
        encoded_direction, position = divmod(idx, cells)
        row, col = divmod(position, self.pad_to)
        is_pass, is_build = encoded_direction == 8, encoded_direction == 9
        is_half = 4 <= encoded_direction < 8
        direction = 0 if is_pass or is_build else encoded_direction - 4 if is_half else encoded_direction
        return (1 if is_pass else 2 if is_build else 0, row, col, direction, int(is_half))

    def tactical_index(self, logits, obs, mask):
        # The verifier is deliberately NumPy: it is cheap and runs after inference.
        return NumpyNetwork.tactical_index(self, logits, obs, mask)


def main():
    first = sys.stdin.readline()
    if not first:
        return
    _player_id, height, width = map(int, first.split())
    network = Network(os.path.join(os.path.dirname(__file__), "averagejoe_model.safetensors"))
    if height > network.pad_to or width > network.pad_to:
        raise ValueError(f"board {height}x{width} exceeds trained pad size {network.pad_to}")
    state = ObservationState(network.pad_to)
    while True:
        scalar_line = sys.stdin.readline()
        if not scalar_line:
            return
        turn, my_land, my_army, opp_land, opp_army = map(int, scalar_line.split())
        types = np.asarray(read_grid(sys.stdin, height), np.int32)
        owners = np.asarray(read_grid(sys.stdin, height), np.int32)
        armies = np.asarray(read_grid(sys.stdin, height), np.float32)
        raw, mask = raw_observation_and_mask(turn, my_land, my_army, opp_land, opp_army, types, owners, armies)
        augmented, temporal = state.augment(raw)
        action = network.action(augmented, mask, temporal)
        sys.stdout.write(" ".join(map(str, action)) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
