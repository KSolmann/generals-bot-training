"""PPO algorithm: GAE, clipped surrogate update, and training loop."""

import json
import os
import time
from functools import partial
import jax
import jax.numpy as jnp
import jax.random as jrandom
import equinox as eqx

from generals.core.env import GeneralsEnv
from train.rewards import win_lose_reward
from train.rollout_selfplay import collect_rollout as collect_rollout_self
from train.rollout_league import collect_rollout as collect_rollout_league
from train.evaluations import periodic_eval, EvalCtx
from evals.agent import Agent
from evals.ref_eval import load_refs


def league_frozen_scale(global_iteration, warmup_iters, ramp_iters):
    """Scale frozen weights from zero after warmup to their target mixture."""
    if global_iteration < warmup_iters:
        return 0.0
    if ramp_iters <= 0:
        return 1.0
    return min((global_iteration - warmup_iters) / ramp_iters, 1.0)


def _write_resume_metadata(ckpt_dir, checkpoint_path, ema_checkpoint,
                           local_iteration, global_iteration, curriculum_stage):
    """Atomically record the non-array state needed for an honest resume."""
    metadata = {
        "checkpoint": checkpoint_path,
        "ema_checkpoint": ema_checkpoint,
        "local_iteration": int(local_iteration),
        "global_iteration": int(global_iteration),
        "iteration_offset": int(global_iteration),
        "curriculum_stage": int(curriculum_stage),
    }
    targets = [
        checkpoint_path + ".state.json",
        os.path.join(ckpt_dir, "resume_state.json"),
    ]
    for target in targets:
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(metadata, f, separators=(",", ":"))
            f.write("\n")
        os.replace(tmp, target)


# ---- GAE ----


@jax.jit
def compute_gae(rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
    _, N = rewards.shape

    def scan_fn(last_adv, inputs):
        reward, value, next_value, terminated, truncated = inputs
        done_bool = terminated | truncated
        done = done_bool.astype(jnp.float32)

        # A time-limit draw is a real terminal outcome in this competition,
        # not an unknown continuation. Its target is zero. ``next_value`` at
        # this boundary belongs to the auto-reset board.
        bootstrap = jnp.where(done_bool, 0.0, next_value)
        delta = reward + gamma * bootstrap - value

        nonterminal = 1.0 - done
        adv = delta + gamma * gae_lambda * nonterminal * last_adv
        return adv, adv

    inputs = (rewards[::-1], values[::-1], next_values[::-1], terminated[::-1], truncated[::-1])
    _, advs_rev = jax.lax.scan(scan_fn, jnp.zeros(N), inputs)
    return advs_rev[::-1]


def compute_mc_returns(rewards, terminated, truncated, gamma):
    """True discounted MC returns (no bootstrapping).

    Also returns a validity mask: 1.0 for timesteps whose episode
    completed (terminated or truncated) within the rollout, 0.0 for
    timesteps in episodes still running at the rollout boundary.
    """
    _, N = rewards.shape

    def scan_fn(carry, inputs):
        next_ret, next_valid = carry
        rew, term, trunc = inputs
        done = (term | trunc).astype(jnp.float32)
        # On done: return is just this reward (episode ended). Mark valid.
        # Otherwise: accumulate and inherit validity from the future.
        ret = rew + gamma * next_ret * (1.0 - done)
        valid = jnp.where(done, 1.0, next_valid)
        return (ret, valid), (ret, valid)

    init = (jnp.zeros(N), jnp.zeros(N))
    _, (mc_rets, valid) = jax.lax.scan(
        scan_fn, init, (rewards[::-1], terminated[::-1], truncated[::-1])
    )
    return mc_rets[::-1], valid[::-1]


# ---- Value loss ----


def make_value_loss_fn(cfg):
    """Return a jittable value loss function based on config.

    MSE: val_aux is a scalar, returns 0.5 * (val - ret)^2
    CE:  val_aux is (num_bins,) logits, returns HL-Gauss cross-entropy
    """
    if cfg.value_loss not in ("mse", "ce"):
        raise ValueError(f"Unknown value_loss '{cfg.value_loss}'. Must be 'mse' or 'ce'.")
    if cfg.value_loss == "ce":
        bin_centers = jnp.linspace(cfg.v_min, cfg.v_max, cfg.num_bins)
        half_width = (cfg.v_max - cfg.v_min) / (cfg.num_bins - 1) / 2.0
        sigma = cfg.hl_sigma

        def value_loss_fn(logits, ret):
            upper = (bin_centers + half_width - ret) / sigma
            lower = (bin_centers - half_width - ret) / sigma
            target_probs = jax.scipy.stats.norm.cdf(upper) - jax.scipy.stats.norm.cdf(lower)
            target_probs = target_probs / jnp.maximum(jnp.sum(target_probs), 1e-8)
            log_probs = jax.nn.log_softmax(logits)
            return -jnp.sum(target_probs * log_probs)

        return value_loss_fn
    else:
        def value_loss_fn(val, ret):
            return 0.5 * (val - ret) ** 2

        return value_loss_fn


# ---- PPO ----


def ppo_update(network, opt_state, batch, optimizer, key, clip_eps, vf_coef,
               ent_coef, magnet_coef, castle_magnet_coef, minibatch_size,
               value_loss_fn, policy_idx, magnet_fn=None,
               castle_teacher_fn=None, full_data_critic=True,
               axis_name="devices"):
    """One PPO epoch with role-specific sample distributions.

    With ``full_data_critic``, every rollout state trains the critic and castle
    teacher while policy terms use ``policy_idx``. Without it, all loss terms
    use only ``policy_idx``, reproducing the legacy AverageJoe update.
    """
    obs, masks, temporal, actions, old_lps, advs, rets, train_mask = batch
    total = obs.shape[0] * obs.shape[1]

    # Flatten time and env dims (views — no allocation)
    obs_f = obs.reshape(total, *obs.shape[2:])
    masks_f = masks.reshape(total, *masks.shape[2:])
    temporal_f = temporal.reshape(total, *temporal.shape[2:])
    actions_f = actions.reshape(total, -1)
    old_lps_f = old_lps.reshape(-1)
    advs_f = advs.reshape(-1)
    rets_f = rets.reshape(-1)
    mask_f = train_mask.reshape(-1)

    # The default update visits the complete rollout exactly once. The legacy
    # path instead shuffles and visits only the selected indices.
    policy_mask_f = jnp.zeros(total, dtype=jnp.float32).at[policy_idx].set(1.0)
    sample_idx = (
        jnp.arange(total, dtype=jnp.int32)
        if full_data_critic else policy_idx
    )
    n_samples = sample_idx.shape[0]
    num_batches = n_samples // minibatch_size
    perm = jrandom.permutation(key, n_samples)
    shuffled_idx = sample_idx[perm]
    idx_mb = shuffled_idx.reshape(num_batches, minibatch_size)

    if castle_teacher_fn is None:
        castle_targets_f = jnp.zeros(total, dtype=jnp.int32)
        castle_recommend_f = jnp.zeros(total, dtype=jnp.float32)
    else:
        castle_targets_f, castle_recommend_f = jax.vmap(castle_teacher_fn)(
            obs_f, masks_f)
        castle_recommend_f = castle_recommend_f.astype(jnp.float32)

    value_mask_f = (
        mask_f if full_data_critic else policy_mask_f * mask_f)
    castle_mask_f = castle_recommend_f * value_mask_f
    policy_count = jnp.sum(policy_mask_f * mask_f)
    value_count = jnp.sum(value_mask_f)
    castle_count = jnp.sum(castle_mask_f)
    policy_scale = num_batches / jnp.maximum(policy_count, 1.0)
    value_scale = num_batches / jnp.maximum(value_count, 1.0)
    castle_scale = num_batches / jnp.maximum(castle_count, 1.0)

    def scan_body(carry, mb_idx):
        network, opt_state = carry
        mb_obs = obs_f[mb_idx]
        mb_masks = masks_f[mb_idx]
        mb_temporal = temporal_f[mb_idx]
        mb_actions = actions_f[mb_idx]
        mb_old_lps = old_lps_f[mb_idx]
        mb_advs = advs_f[mb_idx]
        mb_rets = rets_f[mb_idx]
        mb_mask = mask_f[mb_idx]
        mb_policy_mask = policy_mask_f[mb_idx] * mb_mask
        mb_value_mask = value_mask_f[mb_idx]
        mb_castle_targets = castle_targets_f[mb_idx]
        mb_castle_recommend = castle_mask_f[mb_idx]

        def loss_fn(net):
            def single_loss(o, m, td, a, old_lp, adv, ret, castle_target):
                _, val, lp, ent, val_aux, p_dist = net(o, m, td, None, a)
                log_ratio = lp - old_lp
                ratio = jnp.exp(log_ratio)
                # Standard PPO clipped objective
                pg1 = -adv * ratio
                pg2 = -adv * jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps)
                policy_loss = jnp.maximum(pg1, pg2)
                value_loss = value_loss_fn(val_aux, ret)
                clipped = (jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32)
                approx_kl = ratio - 1.0 - log_ratio
                # Exploration and heuristic anchoring are separate controls.
                # Plain entropy PPO is recovered when magnet_fn is None.
                magnet_kl = (
                    jnp.asarray(0.0)
                    if magnet_fn is None
                    else -ent - jnp.sum(
                        p_dist * jnp.log(magnet_fn(o, m) + 1e-10)
                    )
                )
                castle_teacher_prob = p_dist[castle_target]
                castle_imitation_loss = -jnp.log(castle_teacher_prob + 1e-10)
                return {
                    "policy_loss": policy_loss, "value_loss": value_loss, "entropy": ent,
                    "clip_fraction": clipped, "approx_kl": approx_kl, "ratio": ratio,
                    "log_ratio": log_ratio, "lp": lp, "old_lp": old_lp,
                    "magnet_kl": magnet_kl,
                    "castle_imitation_loss": castle_imitation_loss,
                    "castle_teacher_prob": castle_teacher_prob,
                }

            s = jax.vmap(single_loss)(
                mb_obs, mb_masks, mb_temporal, mb_actions, mb_old_lps, mb_advs, mb_rets,
                mb_castle_targets,
            )

            # Scale each minibatch so the mean of the reported minibatch
            # metrics equals the full role-specific mean. This is especially
            # important for sparse castle recommendations.
            policy_loss = (
                s["policy_loss"] * mb_policy_mask).sum() * policy_scale
            value_loss = (
                s["value_loss"] * mb_value_mask).sum() * value_scale
            entropy = (s["entropy"] * mb_policy_mask).sum() * policy_scale
            magnet_kl = (
                s["magnet_kl"] * mb_policy_mask).sum() * policy_scale
            castle_loss = (
                s["castle_imitation_loss"] * mb_castle_recommend
            ).sum() * castle_scale
            castle_prob = (
                s["castle_teacher_prob"] * mb_castle_recommend
            ).sum() * castle_scale
            mean_loss = (
                policy_loss + vf_coef * value_loss
                - ent_coef * entropy + magnet_coef * magnet_kl
                + castle_magnet_coef * castle_loss
            )

            def policy_mean(values):
                return (values * mb_policy_mask).sum() * policy_scale

            neg_inf = jnp.asarray(-jnp.inf, dtype=s["approx_kl"].dtype)
            pos_inf = jnp.asarray(jnp.inf, dtype=s["approx_kl"].dtype)
            # Per-minibatch summary; key name carries the cross-minibatch
            # reduction (max_*/min_* -> max/min, else mean).
            stats = {
                "total_loss": mean_loss,
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
                "clip_fraction": policy_mean(s["clip_fraction"]),
                "approx_kl": policy_mean(s["approx_kl"]),
                "mean_ratio": policy_mean(s["ratio"]),
                "magnet_kl": magnet_kl,
                "castle_imitation_loss": castle_loss,
                "castle_teacher_rate": mb_castle_recommend.mean(),
                "castle_teacher_prob": castle_prob,
                "max_kl": jnp.where(
                    mb_policy_mask > 0, s["approx_kl"], neg_inf).max(),
                "max_ratio": jnp.where(
                    mb_policy_mask > 0, s["ratio"], neg_inf).max(),
                "min_log_ratio": jnp.where(
                    mb_policy_mask > 0, s["log_ratio"], pos_inf).min(),
                "max_log_ratio": jnp.where(
                    mb_policy_mask > 0, s["log_ratio"], neg_inf).max(),
                "min_lp": jnp.where(
                    mb_policy_mask > 0, s["lp"], pos_inf).min(),
                "max_lp": jnp.where(
                    mb_policy_mask > 0, s["lp"], neg_inf).max(),
                "min_old_lp": jnp.where(
                    mb_policy_mask > 0, s["old_lp"], pos_inf).min(),
                "max_old_lp": jnp.where(
                    mb_policy_mask > 0, s["old_lp"], neg_inf).max(),
            }
            return mean_loss, stats

        (loss, stats), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(network)
        # Multi-device PPO averages gradients across replicas. On a single
        # GPU there is no replica axis; using pmap solely to create one has
        # proven unstable with this ROCm/JAX combination.
        if axis_name is not None:
            grads = jax.lax.pmean(grads, axis_name=axis_name)

        # Gradient norms (total, actor, critic)
        grad_leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_array))
        stats["grad_norm"] = jnp.sqrt(sum(jnp.sum(g**2) for g in grad_leaves))
        policy_grads = jax.tree.leaves(eqx.filter(grads.policy_head, eqx.is_array))
        stats["actor_grad_norm"] = jnp.sqrt(sum(jnp.sum(g**2) for g in policy_grads))
        value_grads = jax.tree.leaves(eqx.filter(grads.value_head, eqx.is_array))
        stats["critic_grad_norm"] = jnp.sqrt(sum(jnp.sum(g**2) for g in value_grads))

        updates, opt_state = optimizer.update(grads, opt_state, network)
        network = eqx.apply_updates(network, updates)
        return (network, opt_state), stats

    (network, opt_state), stacked = jax.lax.scan(scan_body, (network, opt_state), idx_mb)

    # Reduce across minibatches; key name carries the reduction.
    def _reduce(k, v):
        if k.startswith("max_"):
            return jnp.max(v)
        if k.startswith("min_"):
            return jnp.min(v)
        return jnp.mean(v)
    result = {k: _reduce(k, v) for k, v in stacked.items()}
    return network, opt_state, result


# ---- Training Loop ----


def train(env, pool, network, optimizer, opt_state, logger, key, cfg, bundle, ckpt_dir, run_name):
    """Main PPO training loop with multi-GPU data parallelism via pmap."""
    num_envs = cfg.num_envs
    num_devices = jax.device_count()
    grid_size = cfg.pad_to
    current_gamma = cfg.gamma
    gamma_anneal = cfg.gamma_anneal_iters > 0 and cfg.gamma_end != cfg.gamma
    iter_offset = getattr(cfg, 'iteration_offset', 0)
    reward_fn = win_lose_reward

    init_obs_state_fn = bundle["init_obs_state"]
    augment_fn = bundle["augment_obs"]
    reset_fn = bundle["reset_obs_state"]
    greedy_fn = bundle["greedy_action"]
    value_loss_fn = make_value_loss_fn(cfg)

    league_enabled = cfg.league_enabled
    if league_enabled and num_devices != 1:
        raise ValueError(
            "V2 league rollout currently supports one training device; "
            "standard self-play remains multi-device")

    league_choices = []
    if league_enabled:
        if cfg.league_self_play_weight > 0:
            league_choices.append({
                "name": "current_self",
                "weight": float(cfg.league_self_play_weight),
                "agent": None,
                "bundle": bundle,
                "frozen": False,
            })
        for spec in cfg.league_opponent_specs:
            checkpoint_path = os.path.abspath(spec.checkpoint)
            config_path = os.path.abspath(
                spec.config
                or os.path.join(os.path.dirname(checkpoint_path), "config.yaml")
            )
            if not os.path.isfile(checkpoint_path):
                raise FileNotFoundError(
                    f"league checkpoint does not exist: {checkpoint_path}")
            if not os.path.isfile(config_path):
                raise FileNotFoundError(
                    f"league config does not exist: {config_path}")
            opponent = Agent.load(checkpoint_path, config_path)
            if opponent.pad_to != cfg.pad_to:
                raise ValueError(
                    f"league opponent {checkpoint_path!r} uses pad_to="
                    f"{opponent.pad_to}, learner uses pad_to={cfg.pad_to}")
            league_choices.append({
                "name": spec.name or opponent.name,
                "weight": float(spec.weight),
                "agent": opponent,
                "bundle": opponent.bundle,
                "frozen": True,
            })
        total_weight = sum(choice["weight"] for choice in league_choices)
        league_probabilities = jnp.asarray([
            choice["weight"] / total_weight for choice in league_choices
        ])
        print(
            "League opponents: "
            + ", ".join(
                f"{choice['name']}={choice['weight'] / total_weight:.0%}"
                for choice in league_choices
            )
        )
        if cfg.league_frozen_warmup_iters or cfg.league_frozen_ramp_iters:
            print(
                "League frozen schedule: "
                f"warmup={cfg.league_frozen_warmup_iters}, "
                f"ramp={cfg.league_frozen_ramp_iters} global iterations"
            )
    else:
        league_probabilities = None

    # Keep a size-one leading device axis on single GPU so the remainder of the
    # training loop (metrics, EMA, checkpoints) is shared with multi-GPU. The
    # actual computation uses jit, not pmap, which avoids an unnecessary and
    # ROCm-unstable replica axis.
    single_device = num_devices == 1
    def _with_device_axis(tree):
        return jax.tree.map(lambda x: x[None], tree)

    def _batched_obs_state_for(network_bundle):
        single = network_bundle["init_obs_state"](grid_size, cfg.pad_to)
        return jax.tree.map(
            lambda x: jnp.tile(x, (num_envs, *([1] * x.ndim))),
            single,
        )

    # Partition network for data parallelism; on one GPU these are simply
    # arrays with a retained leading size-one axis.
    params, static = eqx.partition(network, eqx.is_array)
    if single_device:
        params = _with_device_axis(params)
        opt_state = _with_device_axis(opt_state)
    else:
        params = jax.device_put_replicated(params, jax.devices())
        opt_state = jax.device_put_replicated(opt_state, jax.devices())

    # Replicate the pregenerated pool before environment initialization. Start
    # each lane at an independently sampled pool entry (including rectangular
    # boards) and at a different next-reset cursor. The old max-square init
    # made every lane eventually begin walking the pool from index zero.
    pool_rep = _with_device_axis(pool) if single_device else jax.device_put_replicated(pool, jax.devices())

    # Per-device environment init
    def _init_envs(key, pool_batch):
        idx = jrandom.randint(key, (num_envs,), 0, pool_batch.armies.shape[0])
        states = jax.tree.map(lambda x: x[idx], pool_batch)
        return states._replace(pool_idx=(idx + 1) % pool_batch.armies.shape[0])
    if single_device:
        p_init_envs = jax.jit(lambda keys, pool_r: _with_device_axis(
            _init_envs(keys[0], jax.tree.map(lambda x: x[0], pool_r))))
    else:
        p_init_envs = jax.pmap(_init_envs)

    key, init_key = jrandom.split(key)
    states = p_init_envs(
        jrandom.split(init_key, num_devices), pool_rep)  # (D, num_envs, ...)

    # Initialize per-network observation state (batched across envs, replicated across devices)
    single_state = init_obs_state_fn(grid_size, cfg.pad_to)
    batched_obs_state = jax.tree.map(
        lambda x: jnp.tile(x, (num_envs, *([1] * x.ndim))),
        single_state,
    )
    if single_device:
        obs_state_p0 = _with_device_axis(batched_obs_state)
        obs_state_p1 = _with_device_axis(batched_obs_state)
    else:
        obs_state_p0 = jax.device_put_replicated(batched_obs_state, jax.devices())
        obs_state_p1 = jax.device_put_replicated(batched_obs_state, jax.devices())

    # Stable per-lane seats prevent learner/opponent observation memories from
    # swapping identities. Alternating lanes balances both player positions.
    league_seats = jnp.arange(num_envs, dtype=jnp.int32) % 2
    active_league_choice = -1
    active_opponent_name = "self-play"
    current_frozen_scale = 1.0

    # Per-device PRNG keys
    keys = jrandom.split(key, num_devices)

    # ---- pmap wrappers (closures over static args) ----

    def _rollout_self(params, states, key, osp0, osp1, pool_r, gamma):
        network = eqx.combine(params, static)
        return collect_rollout_self(
            states, env, network, key, cfg.num_steps, osp0, osp1,
            grid_size, reward_fn, augment_fn, reset_fn, gamma,
            symmetry_augmentation=cfg.symmetry_augmentation, pool=pool_r)
    if single_device:
        def _single_rollout(params_r, states_r, keys_r, osp0_r, osp1_r, pool_r, gamma_r):
            net = eqx.combine(jax.tree.map(lambda x: x[0], params_r), static)
            result = collect_rollout_self(
                jax.tree.map(lambda x: x[0], states_r), env, net, keys_r[0], cfg.num_steps,
                jax.tree.map(lambda x: x[0], osp0_r), jax.tree.map(lambda x: x[0], osp1_r),
                grid_size, reward_fn, augment_fn, reset_fn, gamma_r[0],
                symmetry_augmentation=cfg.symmetry_augmentation,
                pool=jax.tree.map(lambda x: x[0], pool_r))
            return _with_device_axis(result)
        p_rollout_self = jax.jit(_single_rollout)
    else:
        p_rollout_self = jax.pmap(_rollout_self)

    def _compute_gae(rews, vals, next_vals, terminated, truncated, gamma):
        return compute_gae(rews, vals, next_vals, terminated, truncated, gamma, cfg.gae_lambda)
    if single_device:
        p_gae = jax.jit(lambda rews, vals, next_vals, terminated, truncated, gamma:
                        _with_device_axis(_compute_gae(
                            rews[0], vals[0], next_vals[0], terminated[0], truncated[0], gamma[0])))
        p_mc_returns = jax.jit(lambda rews, terminated, truncated, gamma:
                               _with_device_axis(compute_mc_returns(
                                   rews[0], terminated[0], truncated[0], gamma[0])))

        @jax.jit
        def _normalize_advs(advs):
            return (advs - advs.mean()) / (advs.std() + 1e-8)
    else:
        p_gae = jax.pmap(_compute_gae)
        p_mc_returns = jax.pmap(compute_mc_returns)

        @partial(jax.pmap, axis_name='devices')
        def _normalize_advs(advs):
            mean = jax.lax.pmean(advs.mean(), axis_name='devices')
            mean_sq = jax.lax.pmean((advs ** 2).mean(), axis_name='devices')
            std = jnp.sqrt(jnp.maximum(mean_sq - mean ** 2, 0.0))
            return (advs - mean) / (std + 1e-8)

    from train.magnet import (
        castle_specialist_target, competition_magnet, expander_magnet,
    )
    use_magnet = cfg.magnet_coef_start != 0.0 or cfg.magnet_coef_end != 0.0
    magnet_fn = (competition_magnet if env.build_castles else expander_magnet) if use_magnet else None
    if magnet_fn is None:
        print("Policy magnet: disabled (plain entropy PPO)")
    else:
        print(
            f"Policy magnet: {magnet_fn.__name__} "
            f"({cfg.magnet_coef_start:g} -> {cfg.magnet_coef_end:g})"
        )

    castle_teacher_fn = None
    if cfg.castle_training:
        if not env.build_castles:
            raise ValueError(
                "castle_training requires an environment with castle building")
        castle_teacher_fn = partial(
            castle_specialist_target,
            min_margin=cfg.castle_teacher_min_margin,
        )
        castle_phase_start = (
            iter_offset if cfg.castle_magnet_schedule_offset < 0
            else cfg.castle_magnet_schedule_offset
        )
        print(
            "Castle specialist: enabled "
            f"({cfg.castle_magnet_coef_start:g} -> "
            f"{cfg.castle_magnet_coef_end:g}, "
            f"{cfg.castle_magnet_decay_iters} iters, "
            f"start={castle_phase_start}, "
            f"margin={cfg.castle_teacher_min_margin:g})"
        )
    else:
        castle_phase_start = iter_offset
        print("Castle specialist: disabled")

    def _ppo_step(params, opt_state, batch, key, ent_coef, magnet_coef,
                  castle_magnet_coef, sample_idx):
        network = eqx.combine(params, static)
        network, opt_state, result = ppo_update(
            network, opt_state, batch, optimizer, key,
            cfg.clip_eps, cfg.vf_coef, ent_coef, magnet_coef,
            castle_magnet_coef, cfg.minibatch_size, value_loss_fn, sample_idx,
            magnet_fn=magnet_fn, castle_teacher_fn=castle_teacher_fn,
            full_data_critic=cfg.full_data_critic)
        new_params, _ = eqx.partition(network, eqx.is_array)
        result = jax.lax.pmean(result, axis_name='devices')
        return new_params, opt_state, result
    if single_device:
        def _single_ppo_step(params_r, opt_state_r, batch, epoch_keys, ent_coefs,
                             magnet_coefs, castle_magnet_coefs, sample_idx):
            net = eqx.combine(jax.tree.map(lambda x: x[0], params_r), static)
            new_net, new_opt, result = ppo_update(
                net, jax.tree.map(lambda x: x[0], opt_state_r),
                jax.tree.map(lambda x: x[0], batch), optimizer, epoch_keys[0],
                cfg.clip_eps, cfg.vf_coef, ent_coefs[0], magnet_coefs[0],
                castle_magnet_coefs[0], cfg.minibatch_size, value_loss_fn,
                sample_idx[0], magnet_fn=magnet_fn,
                castle_teacher_fn=castle_teacher_fn,
                full_data_critic=cfg.full_data_critic, axis_name=None)
            new_params, _ = eqx.partition(new_net, eqx.is_array)
            return _with_device_axis(new_params), _with_device_axis(new_opt), _with_device_axis(result)
        p_ppo_step = jax.jit(_single_ppo_step)
        p_split_key = jax.jit(lambda k: _with_device_axis(jrandom.split(k[0])))
    else:
        p_ppo_step = jax.pmap(_ppo_step, axis_name='devices')
        p_split_key = jax.pmap(lambda k: jrandom.split(k))  # returns (D, 2, ...)

    def _get_network():
        """Extract single-device network from replicated params (device 0)."""
        return eqx.combine(jax.tree.map(lambda x: x[0], params), static)

    def _get_opt_state():
        """Extract single-device optimizer state from replicated (device 0)."""
        return jax.tree.map(lambda x: x[0], opt_state)

    # Role-specific sample selection. The default is top signed advantage with
    # a full critic; the legacy experiment uses absolute advantage and updates
    # every loss only on the retained quarter.
    rollout_seats = 1 if league_enabled else 2
    per_device_total = cfg.num_steps * rollout_seats * num_envs
    if per_device_total % cfg.minibatch_size != 0:
        raise ValueError(
            "full-distribution critic requires the per-device rollout size "
            "to be divisible by minibatch_size"
        )
    n_keep = int(per_device_total * cfg.adv_top_frac)
    n_keep = (n_keep // cfg.minibatch_size) * cfg.minibatch_size
    if n_keep == 0:
        raise ValueError(
            "adv_top_frac retained zero complete policy minibatches")
    critic_samples = per_device_total if cfg.full_data_critic else n_keep
    print(
        "Update sampling: "
        f"policy top-{cfg.adv_selection}-adv {n_keep}/{per_device_total} "
        f"({n_keep / per_device_total:.1%}), "
        f"critic {critic_samples}/{per_device_total} "
        f"({critic_samples / per_device_total:.1%})"
    )

    def _top_idx(advs):
        flat_advs = advs.reshape(-1)
        scores = (
            jnp.abs(flat_advs)
            if cfg.adv_selection == "absolute" else flat_advs)
        _, top_idx = jax.lax.top_k(scores, n_keep)
        return top_idx
    if single_device:
        _compute_top_idx = jax.jit(lambda advs: _with_device_axis(_top_idx(advs[0])))
    else:
        _compute_top_idx = jax.pmap(_top_idx)

    # Multi-stage curriculum
    curriculum_stages = cfg.curriculum_stages or []
    current_stage_idx = cfg.curriculum_start_stage if curriculum_stages else -1
    last_eval_wr = 0.0  # most recent eval win-rate vs random (for curriculum gating)

    # EMA network (stored on CPU, updated every iteration, saved alongside regular checkpoints)
    ema_decay = cfg.ema_decay
    if cfg.ema_checkpoint:
        ema_network = eqx.tree_deserialise_leaves(cfg.ema_checkpoint, _get_network())
        ema_params, _ = eqx.partition(ema_network, eqx.is_array)
        print(f"Loaded EMA weights from {cfg.ema_checkpoint}")
    else:
        ema_params = jax.tree.map(lambda x: x[0].copy(), params)  # init from device 0

    # Clone the active environment explicitly. This matters for competition
    # curricula: the preset establishes the rules, then the current stage
    # changes only its spawn-distance range.
    eval_env = GeneralsEnv(
        min_grid_size=env.min_grid_size, max_grid_size=env.max_grid_size,
        pad_to=env.pad_to, min_generals_distance=env.min_generals_distance,
        max_generals_distance=env.max_generals_distance,
        truncation=env.truncation, castle_val_range=env.castle_val_range,
        num_cities_range=env.num_castles_range,
        mountain_density_range=env.mountain_density_range,
        perfect_info=env.perfect_info, build_castles=env.build_castles,
        deathtouch_turn=env.deathtouch_turn,
        pool_size=1000,
    )
    key, eval_env_key = jrandom.split(key)
    eval_pool, _ = eval_env.reset(eval_env_key)

    # Reference ELO eval setup
    ref_agents = None
    ref_h2h = None
    ref_eval_env = None
    ref_eval_pool = None
    if cfg.ref_eval_every > 0 and cfg.ref_eval_dir and os.path.isdir(cfg.ref_eval_dir):
        import copy, json as _json
        ref_agents = load_refs(cfg.ref_eval_dir)
        if cfg.ref_eval_matrix:
            matrix_path = cfg.ref_eval_matrix
        else:
            preferred = os.path.join(cfg.ref_eval_dir, "ref_matrix.json")
            legacy = os.path.join(cfg.ref_eval_dir, "h2h.json")
            matrix_path = preferred if os.path.exists(preferred) else legacy
        if os.path.exists(matrix_path):
            with open(matrix_path, encoding="utf-8") as matrix_file:
                matrix_data = _json.load(matrix_file)
            ref_h2h = matrix_data.get("h2h", matrix_data)
        else:
            print(f"WARNING: No ref matrix at {matrix_path}, ref-vs-ref results will be missing")
            ref_h2h = {}
        _ref_cfg = copy.copy(cfg)
        _ref_cfg.truncation = cfg.ref_eval_truncation or cfg.truncation
        ref_eval_env = GeneralsEnv(
            min_grid_size=(cfg.ref_eval_min_grid_size
                           if cfg.ref_eval_min_grid_size is not None else eval_env.min_grid_size),
            max_grid_size=(cfg.ref_eval_max_grid_size
                           if cfg.ref_eval_max_grid_size is not None else eval_env.max_grid_size),
            pad_to=eval_env.pad_to,
            min_generals_distance=(cfg.ref_eval_min_generals_distance
                                   if cfg.ref_eval_min_generals_distance is not None
                                   else eval_env.min_generals_distance),
            max_generals_distance=(cfg.ref_eval_max_generals_distance
                                   if cfg.ref_eval_max_generals_distance is not None
                                   else eval_env.max_generals_distance),
            truncation=_ref_cfg.truncation,
            num_cities_range=(
                cfg.ref_eval_num_castles_min if cfg.ref_eval_num_castles_min is not None else eval_env.num_castles_range[0],
                cfg.ref_eval_num_castles_max if cfg.ref_eval_num_castles_max is not None else eval_env.num_castles_range[1],
            ),
            castle_val_range=(
                cfg.ref_eval_castle_val_min if cfg.ref_eval_castle_val_min is not None else eval_env.castle_val_range[0],
                cfg.ref_eval_castle_val_max if cfg.ref_eval_castle_val_max is not None else eval_env.castle_val_range[1],
            ),
            mountain_density_range=eval_env.mountain_density_range,
            perfect_info=eval_env.perfect_info,
            build_castles=eval_env.build_castles,
            deathtouch_turn=eval_env.deathtouch_turn,
            pool_size=1000,
        )
        key, _rpool_key = jrandom.split(key)
        ref_eval_pool, _ = ref_eval_env.reset(_rpool_key)
        print(f"REF_EVAL: {len(ref_agents)} refs, {cfg.ref_eval_games} games/side")
    elif cfg.ref_eval_every > 0 and cfg.ref_eval_dir:
        print(f"WARNING: reference checkpoint folder {cfg.ref_eval_dir!r} is missing; reference ELO disabled")

    # Lightweight fixed-opponent benchmarks use the active network config, so
    # they are suitable for snapshots from this architecture without requiring
    # a reference directory or precomputed ELO matrix.
    snapshot_agents = []
    snapshot_eval_env = None
    snapshot_eval_pool = None
    snapshot_paths = cfg.snapshot_eval_checkpoints or []
    if isinstance(snapshot_paths, str):
        snapshot_paths = [p.strip() for p in snapshot_paths.split(",") if p.strip()]
    if cfg.snapshot_eval_every > 0:
        for snapshot_spec in snapshot_paths:
            if isinstance(snapshot_spec, dict):
                snapshot_path = snapshot_spec.get("checkpoint", "")
                snapshot_config = snapshot_spec.get("config", "")
                snapshot_name = snapshot_spec.get("name", "")
            else:
                snapshot_path = snapshot_spec
                snapshot_config = ""
                snapshot_name = ""
            if not os.path.isfile(snapshot_path):
                print(f"WARNING: snapshot checkpoint {snapshot_path!r} is missing; skipping")
                continue
            if snapshot_config:
                if not os.path.isfile(snapshot_config):
                    print(
                        f"WARNING: snapshot config {snapshot_config!r} is "
                        "missing; skipping"
                    )
                    continue
                snapshot_agent = Agent.load(snapshot_path, snapshot_config)
            else:
                snapshot_agent = Agent.from_config(snapshot_path, cfg)
            if snapshot_name:
                snapshot_agent.name = snapshot_name
            snapshot_agents.append(snapshot_agent)
        if snapshot_agents:
            print(
                f"SNAPSHOT_EVAL: {len(snapshot_agents)} fixed opponents, "
                f"{cfg.snapshot_eval_games} games/seat every "
                f"{cfg.snapshot_eval_every} iterations"
            )
        elif snapshot_paths:
            print("WARNING: no configured snapshot checkpoints could be loaded")

        # Keep this benchmark distribution fixed even while the training
        # curriculum advances. For competition runs, this is the final pinned
        # ruleset (distance >=17, all 18-21 rectangles).
        if cfg.mode == "competition":
            snapshot_eval_env = GeneralsEnv(mode="competition", pool_size=1000)
        else:
            final_stage = curriculum_stages[-1] if curriculum_stages else None
            snapshot_eval_env = GeneralsEnv(
                min_grid_size=eval_env.min_grid_size,
                max_grid_size=eval_env.max_grid_size,
                pad_to=eval_env.pad_to,
                min_generals_distance=(final_stage.min_generals_distance
                                       if final_stage else eval_env.min_generals_distance),
                max_generals_distance=(final_stage.max_generals_distance
                                       if final_stage else eval_env.max_generals_distance),
                truncation=eval_env.truncation,
                castle_val_range=eval_env.castle_val_range,
                num_cities_range=eval_env.num_castles_range,
                mountain_density_range=eval_env.mountain_density_range,
                perfect_info=eval_env.perfect_info,
                build_castles=eval_env.build_castles,
                deathtouch_turn=eval_env.deathtouch_turn,
                pool_size=1000,
            )
        snapshot_pool_key = jrandom.fold_in(
            jrandom.PRNGKey(cfg.benchmark_seed), jnp.uint32(0))
        snapshot_eval_pool, _ = snapshot_eval_env.reset(snapshot_pool_key)

    ev = EvalCtx(
        bundle=bundle, single_state=single_state,
        augment_fn=augment_fn, reset_fn=reset_fn, greedy_fn=greedy_fn,
        ref_agents=ref_agents, ref_h2h=ref_h2h,
        ref_eval_env=ref_eval_env, ref_eval_pool=ref_eval_pool,
        snapshot_agents=snapshot_agents,
        previous_snapshot_agents=[],
        snapshot_eval_env=snapshot_eval_env,
        snapshot_eval_pool=snapshot_eval_pool,
    )

    mode_str = "league" if league_enabled else "self-play"
    print(f"Training ({mode_str}, {num_devices} device(s))...")
    if cfg.symmetry_augmentation:
        print(
            "Rollout symmetry: random D4 transforms enabled "
            "(actions inverted before env.step)"
        )
    if curriculum_stages:
        initial_stage = curriculum_stages[current_stage_idx]
        logger.log(0, {
            "curriculum/stage": current_stage_idx,
            "curriculum/min_generals_distance": initial_stage.min_generals_distance,
            "curriculum/max_generals_distance": initial_stage.max_generals_distance,
        }, event="curriculum_stage", force_json=True)
    train_start = time.time()
    for it in range(cfg.num_iters):
        # Eval (before training so it==0 gives a baseline)
        network = _get_network()
        on_last_stage = curriculum_stages and current_stage_idx >= len(curriculum_stages) - 1
        eval_freq = cfg.eval_every_after if (cfg.eval_every_after and on_last_stage) else cfg.eval_every
        eval_ran, last_eval_wr, key = periodic_eval(
            it, cfg, eval_freq, network, ema_params, static,
            eval_env, eval_pool, ev, logger, key, last_eval_wr)

        t0 = time.time()

        # Curriculum: advance to next stage when win-rate threshold is met (only on eval iters)
        if eval_ran and curriculum_stages and current_stage_idx < len(curriculum_stages) - 1:
            next_stage = curriculum_stages[current_stage_idx + 1]
            if last_eval_wr >= next_stage.win_rate_threshold:
                current_stage_idx += 1
                stage = next_stage
                print(f"CURRICULUM stage {current_stage_idx}/{len(curriculum_stages)-1} (iter {it}, wr={last_eval_wr:.0%}>={stage.win_rate_threshold:.0%}): "
                      f"dist={stage.min_generals_distance}-{stage.max_generals_distance}")
                logger.log(it, {
                    "curriculum/stage": current_stage_idx,
                    "curriculum/min_generals_distance": stage.min_generals_distance,
                    "curriculum/max_generals_distance": stage.max_generals_distance,
                    "curriculum/trigger_win_rate": last_eval_wr,
                    "curriculum/win_rate_threshold": stage.win_rate_threshold,
                }, event="curriculum_stage", force_json=True)
                # Update env attributes — pool is traced so no rollout recompile needed
                env.min_generals_distance = stage.min_generals_distance
                env.max_generals_distance = stage.max_generals_distance
                if stage.castle_val_min is not None:
                    env.castle_val_range = (stage.castle_val_min, stage.castle_val_max)
                if stage.num_castles_min is not None:
                    env.num_castles_range = (stage.num_castles_min, stage.num_castles_max)
                # Regenerate pool with new params (pool generator recompiles, rollout does NOT)
                key, pool_key = jrandom.split(key)
                pool, _ = env.reset(pool_key)
                pool_rep = _with_device_axis(pool) if single_device else jax.device_put_replicated(pool, jax.devices())
                # New eval env (new object forces JIT retrace of evaluate())
                castle = (stage.castle_val_min, stage.castle_val_max) if stage.castle_val_min is not None else eval_env.castle_val_range
                castles = (stage.num_castles_min, stage.num_castles_max) if stage.num_castles_min is not None else eval_env.num_castles_range
                eval_env = GeneralsEnv(
                    min_grid_size=eval_env.min_grid_size, max_grid_size=eval_env.max_grid_size,
                    pad_to=eval_env.pad_to, min_generals_distance=stage.min_generals_distance,
                    max_generals_distance=stage.max_generals_distance,
                    truncation=eval_env.truncation, castle_val_range=castle,
                    num_cities_range=castles,
                    mountain_density_range=eval_env.mountain_density_range,
                    perfect_info=eval_env.perfect_info,
                    build_castles=eval_env.build_castles,
                    deathtouch_turn=eval_env.deathtouch_turn,
                    pool_size=eval_env.pool_size,
                )
                key, eval_pool_key = jrandom.split(key)
                eval_pool, _ = eval_env.reset(eval_pool_key)
                # Re-init env states from new pool
                key, reinit_key = jrandom.split(key)
                states = p_init_envs(
                    jrandom.split(reinit_key, num_devices), pool_rep)
                if single_device:
                    obs_state_p0 = _with_device_axis(batched_obs_state)
                    opponent_state = batched_obs_state
                    if league_enabled and active_league_choice >= 0:
                        opponent_state = _batched_obs_state_for(
                            league_choices[active_league_choice]["bundle"])
                    obs_state_p1 = _with_device_axis(opponent_state)
                else:
                    obs_state_p0 = jax.device_put_replicated(batched_obs_state, jax.devices())
                    obs_state_p1 = jax.device_put_replicated(batched_obs_state, jax.devices())
                # Update gamma if specified (traced, no recompile needed)
                if stage.gamma is not None:
                    current_gamma = stage.gamma
                print(f"CURRICULUM: regenerated pool")

        # Periodically regenerate the map pool for diversity (no recompile — pool is traced)
        if cfg.reset_pool_every > 0 and it > 0 and it % cfg.reset_pool_every == 0:
            key, pool_key = jrandom.split(key)
            pool, _ = env.reset(pool_key)
            pool_rep = _with_device_axis(pool) if single_device else jax.device_put_replicated(pool, jax.devices())

        # Gamma annealing: update current_gamma (traced through rollout + GAE, no recompile)
        if gamma_anneal:
            frac = min((it + iter_offset) / cfg.gamma_anneal_iters, 1.0)
            current_gamma = cfg.gamma + (cfg.gamma_end - cfg.gamma) * frac

        # Pick one homogeneous opponent for a block. This keeps large batches
        # efficient and causes at most one compilation per opponent shape.
        if league_enabled and (
            active_league_choice < 0
            or it % cfg.league_opponent_switch_every == 0
        ):
            key, league_choice_key = jrandom.split(key)
            current_frozen_scale = league_frozen_scale(
                it + iter_offset,
                cfg.league_frozen_warmup_iters,
                cfg.league_frozen_ramp_iters,
            )
            effective_weights = jnp.asarray([
                choice["weight"] * (
                    current_frozen_scale if choice["frozen"] else 1.0)
                for choice in league_choices
            ])
            effective_probabilities = (
                effective_weights / effective_weights.sum())
            new_choice = int(jrandom.choice(
                league_choice_key,
                len(league_choices),
                p=effective_probabilities,
            ))
            if new_choice != active_league_choice:
                switching_live_opponent = active_league_choice >= 0
                active_league_choice = new_choice
                choice = league_choices[active_league_choice]
                active_opponent_name = choice["name"]
                opponent_batched_state = _batched_obs_state_for(
                    choice["bundle"])
                # Never hand an ongoing partially-observed game from one
                # opponent policy to another. Both policies must begin the
                # new matchup with empty fog/history memory on fresh maps.
                if switching_live_opponent:
                    key, league_reset_key = jrandom.split(key)
                    states = p_init_envs(
                        jrandom.split(league_reset_key, num_devices), pool_rep)
                    obs_state_p0 = _with_device_axis(batched_obs_state)
                obs_state_p1 = _with_device_axis(opponent_batched_state)
                print(
                    f"LEAGUE opponent -> {active_opponent_name} "
                    f"(global iter {it + iter_offset}, "
                    f"fresh games={switching_live_opponent})"
                )

        # Collect rollout.
        t_rollout = time.time()
        gamma_rep = jnp.full(num_devices, current_gamma)
        if league_enabled:
            choice = league_choices[active_league_choice]
            learner_network = eqx.combine(
                jax.tree.map(lambda x: x[0], params), static)
            opponent_network = (
                learner_network
                if choice["agent"] is None
                else choice["agent"].network
            )
            league_result = collect_rollout_league(
                jax.tree.map(lambda x: x[0], states),
                env,
                learner_network,
                opponent_network,
                keys[0],
                cfg.num_steps,
                jax.tree.map(lambda x: x[0], obs_state_p0),
                jax.tree.map(lambda x: x[0], obs_state_p1),
                reward_fn,
                augment_fn,
                choice["bundle"]["augment_obs"],
                gamma_rep[0],
                league_seats,
                symmetry_augmentation=cfg.symmetry_augmentation,
                pool=jax.tree.map(lambda x: x[0], pool_rep),
            )
            (
                states,
                rollout_data,
                keys,
                obs_state_p0,
                obs_state_p1,
            ) = _with_device_axis(league_result)
        else:
            states, rollout_data, keys, obs_state_p0, obs_state_p1 = p_rollout_self(
                params, states, keys, obs_state_p0, obs_state_p1, pool_rep, gamma_rep)
        jax.block_until_ready(states)
        t_rollout = time.time() - t_rollout

        # rollout_data shapes: (D, num_steps, N, ...) where N = 2*num_envs (self) or num_envs
        obs, masks, temporal, actions, lps, vals, next_vals, rews, terminated, truncated, winners, owned_castles = rollout_data
        del rollout_data
        dones = terminated | truncated

        # Standard self-play uses its p0 half; league data is already entirely
        # from the learner's perspective and has exactly num_envs lanes.
        dones_p0 = dones[:, :, :num_envs]
        terminated_p0 = terminated[:, :, :num_envs]
        winners_p0 = winners[:, :, :num_envs]

        # GAE advantages (per-device) — gamma_rep already computed before rollout
        advs = p_gae(rews, vals, next_vals, terminated, truncated, gamma_rep)
        rets = advs + vals
        adv_std_raw = float(advs.std())
        advs = _normalize_advs(advs)

        # Rollout-level diagnostics (before any filtering)
        mean_owned_castles = float(owned_castles.mean()) / num_envs
        build_actions = actions[..., 0] == 2
        build_opportunities = jnp.any(masks[..., 4], axis=(-2, -1))
        build_action_rate = float(build_actions.mean())
        build_opportunity_rate = float(build_opportunities.mean())
        build_given_opportunity = float(build_actions.sum()) / max(
            float(build_opportunities.sum()), 1.0)
        # In symmetric self-play, every terminal +1 for one seat is paired with
        # a -1 for the other, so rews.mean() is identically zero. The absolute
        # mean is the useful sparse-signal density (fraction of samples with a
        # terminal reward, since win/loss rewards have magnitude one).
        mean_reward = float(rews.mean())
        reward_signal_density = float(jnp.abs(rews).mean())
        mean_val = float(vals.mean())
        ret_mean = float(rets.mean())
        ret_std = float(rets.std())
        var_returns = float(jnp.var(rets))
        explained_var = 1.0 - float(jnp.var(rets - vals)) / max(var_returns, 1e-8)
        value_bias = float(jnp.mean(vals - rets))

        # MC explained variance: V(s) vs true discounted returns (no bootstrap)
        mc_rets, mc_valid = p_mc_returns(rews, terminated, truncated, gamma_rep)
        mc_valid_count = float(mc_valid.sum())
        mc_valid_frac = mc_valid_count / max(float(mc_valid.size), 1.0)
        if mc_valid_count > 100:
            mc_diff = (vals - mc_rets) * mc_valid
            mc_mean_ret = float(jnp.sum(mc_rets * mc_valid)) / mc_valid_count
            mc_var_ret = float(jnp.sum(mc_valid * (mc_rets - mc_mean_ret) ** 2) / mc_valid_count)
            mc_ev = 1.0 - float(jnp.sum(mc_diff ** 2) / mc_valid_count) / max(mc_var_ret, 1e-8)
            mc_value_bias = float(jnp.sum(mc_diff) / mc_valid_count)
        else:
            mc_ev = float('nan')
            mc_value_bias = float('nan')

        # PPO update (minibatched, lax.scan over gradient steps)
        t_ppo = time.time()
        # Truncation is an actual draw under the competition rules. These
        # samples now carry a valid zero-outcome target and should be trained.
        train_mask = jnp.ones_like(rews, dtype=jnp.float32)

        # Compute sample indices (no data copies — just indices)
        sample_idx = _compute_top_idx(advs)
        advs_flat = advs.reshape(num_devices, -1)
        filtered_advs = jnp.take_along_axis(advs_flat, sample_idx, axis=1)
        filtered_adv_std = float(filtered_advs.std())
        filtered_adv_mean = float(jnp.abs(filtered_advs).mean())

        batch = (obs, masks, temporal, actions, lps, advs, rets, train_mask)
        metrics = {}
        epochs_used = 0

        # Entropy coefficient schedule
        sched_it = it + iter_offset
        ent_it = max(sched_it - cfg.ent_schedule_offset, 0)
        if cfg.ent_schedule == "power_law":
            current_ent_coef = max(cfg.ent_coef_start / (ent_it + 1) ** cfg.ent_power, cfg.ent_coef_min)
        else:  # linear
            t = min(ent_it / max(cfg.ent_coef_decay_iters, 1), 1.0)
            current_ent_coef = cfg.ent_coef_start + t * (cfg.ent_coef_end - cfg.ent_coef_start)

        # Learning rate
        if getattr(cfg, 'lr_schedule', 'linear') == 'power_law':
            iteration = sched_it + 1.0
            raw = cfg.lr_power_law_numerator / (iteration ** cfg.lr_power_law_exponent)
            current_lr = max(min(raw, cfg.lr_power_law_max), cfg.lr_power_law_min)
        elif cfg.lr_decay_iters > 0:
            t_lr = min(sched_it / cfg.lr_decay_iters, 1.0)
            current_lr = cfg.lr + t_lr * (cfg.final_lr - cfg.lr)
        else:
            current_lr = cfg.lr
        ent_coef_arr = jnp.full(num_devices, current_ent_coef)

        if cfg.magnet_coef_decay_iters > 0:
            magnet_it = max(sched_it - cfg.magnet_schedule_offset, 0)
            t_magnet = min(magnet_it / cfg.magnet_coef_decay_iters, 1.0)
            current_magnet_coef = (
                cfg.magnet_coef_start
                + t_magnet * (cfg.magnet_coef_end - cfg.magnet_coef_start)
            )
        else:
            current_magnet_coef = cfg.magnet_coef_start
        magnet_coef_arr = jnp.full(num_devices, current_magnet_coef)

        if cfg.castle_training:
            if cfg.castle_magnet_decay_iters > 0:
                castle_it = max(sched_it - castle_phase_start, 0)
                t_castle = min(
                    castle_it / cfg.castle_magnet_decay_iters, 1.0)
                current_castle_magnet_coef = (
                    cfg.castle_magnet_coef_start
                    + t_castle * (
                        cfg.castle_magnet_coef_end
                        - cfg.castle_magnet_coef_start
                    )
                )
            else:
                current_castle_magnet_coef = cfg.castle_magnet_coef_start
        else:
            current_castle_magnet_coef = 0.0
        castle_magnet_coef_arr = jnp.full(
            num_devices, current_castle_magnet_coef)

        for _ in range(cfg.num_epochs):
            split = p_split_key(keys)  # (D, 2, ...)
            keys, epoch_keys = split[:, 0], split[:, 1]
            params, opt_state, metrics = p_ppo_step(
                params, opt_state, batch, epoch_keys, ent_coef_arr,
                magnet_coef_arr, castle_magnet_coef_arr, sample_idx)
            epochs_used += 1
            if cfg.target_kl is not None and float(metrics["approx_kl"][0]) > cfg.target_kl:
                break
        jax.block_until_ready(params)
        t_ppo = time.time() - t_ppo

        # Metrics from device 0 (identical across devices due to pmean)
        m = jax.tree.map(lambda x: x[0], metrics)

        elapsed = time.time() - t0
        eps = int(dones_p0.sum())
        wins = int(jnp.sum(terminated_p0 & (winners_p0 == 0)))
        losses = int(jnp.sum(terminated_p0 & (winners_p0 == 1)))
        draws = eps - wins - losses
        wr = wins / max(eps, 1)
        lr = losses / max(eps, 1)
        dr = draws / max(eps, 1)
        samples_per_iter = (
            num_devices * rollout_seats * num_envs * cfg.num_steps)
        sps = samples_per_iter / elapsed

        total_steps_p0 = float(dones_p0.size)
        mean_ep_len = total_steps_p0 / max(eps, 1)

        wall = int(time.time() - train_start)
        hh, mm, ss = wall // 3600, wall % 3600 // 60, wall % 60
        opponent_log = (
            f"Opp: {active_opponent_name} | " if league_enabled else "")
        print(
            f"[{hh:02d}:{mm:02d}:{ss:02d}] Iter {it + 1:3d}/{cfg.num_iters} | Loss: {float(m['total_loss']):.4f} | "
            f"PG: {float(m['policy_loss']):.4f} | "
            f"VF: {float(m['value_loss']):.4f} | "
            f"Ent: {float(m['entropy']):.3f} | "
            f"KL: {float(m['approx_kl']):.4f} | "
            f"Clip: {float(m['clip_fraction']):.2f} | "
            f"GNorm: {float(m['grad_norm']):.2f} | "
            f"EV: {explained_var:.2f} | "
            f"RSignal: {reward_signal_density * 100:.3f}% | "
            f"Eps: {eps:3d} | W/L/D: {wins}/{losses}/{draws} ({wr * 100:.0f}%/{lr * 100:.0f}%/{dr * 100:.0f}%) | "
            f"EpLen: {mean_ep_len:.0f} | "
            f"Castles: {mean_owned_castles:.2f} | "
            f"Build: {build_action_rate * 100:.3f}% "
            f"(legal {build_opportunity_rate * 100:.2f}%) | "
            f"Epochs: {epochs_used}/{cfg.num_epochs} | "
            f"LR: {current_lr:.1e} | "
            f"EntCoef: {current_ent_coef:.2e} | MagCoef: {current_magnet_coef:.2e} | "
            f"CastleCoef: {current_castle_magnet_coef:.2e} | "
            f"{opponent_log}"
            f"SPS: {sps:.0f} | {elapsed:.2f}s (rollout {t_rollout:.2f}s, ppo {t_ppo:.2f}s)"
        )

        log_metrics = {
            "train/wall_time_seconds": wall,
            "train/iteration_seconds": elapsed,
            "train/rollout_seconds": t_rollout,
            "train/ppo_seconds": t_ppo,
            "train/episodes": eps,
            "train/wins": wins,
            "train/losses": losses,
            "train/draws": draws,
            "train/epochs_used": epochs_used,
            "train/epochs_configured": cfg.num_epochs,
            "train/total_loss": m["total_loss"],
            "train/policy_loss": m["policy_loss"],
            "train/value_loss": m["value_loss"],
            "train/entropy": m["entropy"],
            "train/magnet_kl": m["magnet_kl"],
            "train/castle_imitation_loss": m["castle_imitation_loss"],
            "train/castle_teacher_rate": m["castle_teacher_rate"],
            "train/castle_teacher_prob": m["castle_teacher_prob"],
            "train/n_actions": jnp.exp(m["entropy"]),
            "train/clip_fraction": m["clip_fraction"],
            "train/approx_kl": m["approx_kl"],
            "train/mean_ratio": m["mean_ratio"],
            "train/max_ratio": m["max_ratio"],
            "train/grad_norm": m["grad_norm"],
            "train/actor_grad_norm": m["actor_grad_norm"],
            "train/critic_grad_norm": m["critic_grad_norm"],
            "train/explained_variance": explained_var,
            "train/mc_explained_variance": mc_ev,
            "train/value_bias": value_bias,
            "train/mc_value_bias": mc_value_bias,
            "train/mc_valid_frac": mc_valid_frac,
            "train/mean_value": mean_val,
            "train/return_mean": ret_mean,
            "train/return_std": ret_std,
            "train/adv_std_raw": adv_std_raw,
            "train/filtered_adv_std": filtered_adv_std,
            "train/filtered_adv_mean_abs": filtered_adv_mean,
            "train/mean_ep_length": mean_ep_len,
            "train/mean_reward": mean_reward,
            "train/reward_signal_density": reward_signal_density,
            "train/win_rate": wr,
            "train/loss_rate": lr,
            "train/draw_rate": dr,
            "train/mean_owned_castles": mean_owned_castles,
            "train/build_action_rate": build_action_rate,
            "train/build_opportunity_rate": build_opportunity_rate,
            "train/build_given_opportunity": build_given_opportunity,
            "train/sps": sps,
            "train/ent_coef": current_ent_coef,
            "train/magnet_coef": current_magnet_coef,
            "train/castle_magnet_coef": current_castle_magnet_coef,
            "train/lr": current_lr,
            "train/gamma": current_gamma,
        }
        if league_enabled:
            log_metrics.update({
                "league/opponent_index": active_league_choice,
                "league/learner_data_seats": 1.0,
                "league/frozen_scale": current_frozen_scale,
            })
        if curriculum_stages:
            active_stage = curriculum_stages[current_stage_idx]
            log_metrics.update({
                "train/curriculum_stage": current_stage_idx,
                "train/min_generals_distance": active_stage.min_generals_distance,
                "train/max_generals_distance": active_stage.max_generals_distance,
            })
        if cfg.debug:
            log_metrics.update({
                "train/max_kl": m["max_kl"],
                "train/min_log_ratio": m["min_log_ratio"],
                "train/max_log_ratio": m["max_log_ratio"],
                "train/min_lp": m["min_lp"],
                "train/max_lp": m["max_lp"],
                "train/min_old_lp": m["min_old_lp"],
                "train/max_old_lp": m["max_old_lp"],
            })
        logger.log(it + 1, log_metrics)

        # Update EMA params
        current_params = jax.tree.map(lambda x: x[0], params)
        ema_params = jax.tree.map(
            lambda e, c: ema_decay * e + (1 - ema_decay) * c,
            ema_params, current_params)

        # Extract single-device network for checkpointing
        network = _get_network()

        if (it + 1) % cfg.ckpt_every == 0:
            ema_ckpt_path = os.path.join(ckpt_dir, f"{run_name}_ema_{it + 1}.eqx")
            eqx.tree_serialise_leaves(ema_ckpt_path, eqx.combine(ema_params, static))

        if (it + 1) % cfg.save_every == 0:
            path = os.path.join(ckpt_dir, f"{run_name}_{it + 1}.eqx")
            eqx.tree_serialise_leaves(path, (network, _get_opt_state()))
            ema_network = eqx.combine(ema_params, static)
            ema_path = os.path.join(ckpt_dir, f"{run_name}_ema_{it + 1}.eqx")
            eqx.tree_serialise_leaves(ema_path, ema_network)
            ema_latest = os.path.join(ckpt_dir, f"{run_name}_ema.eqx")
            eqx.tree_serialise_leaves(ema_latest, ema_network)
            _write_resume_metadata(
                ckpt_dir=ckpt_dir,
                checkpoint_path=path,
                ema_checkpoint=ema_path,
                local_iteration=it + 1,
                global_iteration=iter_offset + it + 1,
                curriculum_stage=current_stage_idx,
            )
            print(f"  SAVED: {path} + EMA: {ema_path}")

        # Free large arrays to prevent BFC allocator fragmentation on next rollout
        del obs, masks, temporal, actions, lps, advs, rets, train_mask, batch, sample_idx
        del vals, next_vals, rews, terminated, truncated, winners, owned_castles
        del dones, dones_p0, terminated_p0, winners_p0

    return _get_network(), _get_opt_state()
