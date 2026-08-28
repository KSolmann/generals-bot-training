"""Training configuration loaded from YAML with CLI overrides."""

import os
from dataclasses import dataclass, fields
from typing import Optional, List
from ruamel.yaml import YAML


@dataclass
class CurriculumStage:
    """A single curriculum stage. Advances to the next stage when eval
    win-rate vs random >= win_rate_threshold of the *next* stage."""
    min_generals_distance: int
    max_generals_distance: int
    win_rate_threshold: float = 0.85  # win-rate needed to advance *to* this stage
    castle_val_min: Optional[int] = None   # None = inherit from top-level config
    castle_val_max: Optional[int] = None
    num_castles_min: Optional[int] = None
    num_castles_max: Optional[int] = None
    gamma: Optional[float] = None


@dataclass(frozen=True)
class LeagueOpponentSpec:
    """A frozen league opponent and the config needed to reconstruct it."""

    checkpoint: str
    config: str = ""  # default: config.yaml beside the checkpoint
    name: str = ""
    weight: float = 1.0


@dataclass
class Config:
    # Run
    run_name: str = "default"
    mode: str = ""  # "competition" selects the pinned new-rules environment

    # Environment
    pad_to: int = 15
    min_grid_size: int = 15
    max_grid_size: int = 15
    min_generals_distance: int = 4
    max_generals_distance: int = 8
    truncation: int = 512
    mountain_density_min: float = 0.18
    mountain_density_max: float = 0.26

    # Network
    network: str = "history_transformer"
    init_checkpoint: str = ""  # path to .eqx checkpoint to initialize network weights
    ema_checkpoint: str = ""   # path to .eqx checkpoint to initialize EMA weights (default: copy from init_checkpoint)
    ema_decay: float = 0.999

    # Transformer-specific (ignored by other networks)
    depth: int = 6
    embed_dim: int = 256
    n_head: int = 8
    ff_factor: int = 4
    patch_size: int = 1
    conv_dim: int = 128  # local-stem width; 128 keeps the 8M model under 9M params
    use_bf16: bool = False

    # Rollouts
    num_envs: int = 2048
    num_steps: int = 512
    num_iters: int = 800
    minibatch_size: int = 2048
    seed: int = 42

    # Frozen-opponent league. League rollouts train one learner-controlled seat
    # per environment; the other seat is current self-play or a frozen agent.
    league_enabled: bool = False
    league_self_play_weight: float = 0.35
    league_opponents: Optional[list] = None
    league_opponent_switch_every: int = 10
    league_frozen_warmup_iters: int = 0
    league_frozen_ramp_iters: int = 0
    symmetry_augmentation: bool = False  # exact random D4 transform per rollout lane
    tactical_verification: bool = False  # force exact visible general wins at inference
    tactical_verification: bool = False  # force exact visible general wins at inference

    # PPO
    num_epochs: int = 2
    lr: float = 1e-4
    final_lr: float = 0.0  # final LR after cosine decay (0 = no schedule)
    lr_decay_iters: int = 0  # cosine decay over N training iters (0 = no decay)
    lr_schedule: str = "linear"  # "linear" or "power_law"
    lr_power_law_numerator: float = 0.5  # numerator in: clip(num / iter^exp, min, max)
    lr_power_law_exponent: float = 1.1  # exponent in power law decay
    lr_power_law_min: float = 5e-6  # floor for power law LR
    lr_power_law_max: float = 1e-4  # ceiling for power law LR
    # Opt-in remapping for resumes whose number of optimizer updates per
    # rollout iteration changes. At this saved Adam count, iteration_offset is
    # treated as the current global rollout iteration. -1 preserves the legacy
    # optimizer-step schedule exactly.
    lr_optimizer_step_offset: int = -1
    max_grad_norm: float = 0.267  # gradient clipping via optax.clip_by_global_norm
    gamma: float = 1.0
    gamma_end: float = 1.0  # final gamma for linear anneal (if == gamma, no anneal)
    gamma_anneal_iters: int = 0  # anneal gamma linearly over N iters (0 = no anneal)
    iteration_offset: int = 0  # shift LR/entropy/gamma schedules (for checkpoint resumption)
    allow_fresh_optimizer_resume: bool = False  # explicit opt-in for weights-only resumed training
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.01
    ent_coef_end: float = 0.001
    ent_coef_decay_iters: int = 5000
    ent_schedule: str = "linear"  # "linear" or "power_law"
    ent_power: float = 0.3        # exponent for power_law schedule: start / (t+1)^power
    ent_coef_min: float = 0.001   # floor for power_law schedule
    ent_schedule_offset: int = 0  # global iteration where a new entropy phase begins
    magnet_coef_start: float = 0.0 # heuristic KL scaffold; 0 gives plain entropy PPO
    magnet_coef_end: float = 0.0
    magnet_coef_decay_iters: int = 0
    magnet_schedule_offset: int = 0  # global iteration where a new magnet phase begins
    # Optional selective castle specialist. Unlike the broad policy magnet,
    # this is normalized only over teacher-approved build states so rare castle
    # examples are not diluted by every ordinary move in the rollout.
    castle_training: bool = False
    castle_magnet_coef_start: float = 0.05
    castle_magnet_coef_end: float = 0.0
    castle_magnet_decay_iters: int = 5000
    # -1 starts a fresh castle phase at this invocation's iteration_offset.
    castle_magnet_schedule_offset: int = -1
    castle_teacher_min_margin: float = 0.5
    target_kl: float = 0.02
    # Select the most informative PPO samples. ``signed`` plus a full-data
    # critic is the V2 default; ``absolute`` plus a filtered critic reproduces
    # the successful legacy AverageJoe update distribution.
    adv_top_frac: float = 0.25
    adv_selection: str = "signed"  # "signed" or "absolute"
    full_data_critic: bool = True

    # Value loss
    value_loss: str = "mse"    # "mse" or "ce" (HL-Gauss categorical)
    num_bins: int = 128          # number of bins for CE value head
    v_min: float = -1.0        # min value for bin range
    v_max: float = 1.0         # max value for bin range
    hl_sigma: float = 0.75      # sigma for HL-Gauss soft labels

    # Evaluation
    eval_every: int = 5
    eval_every_after: int = 0    # switch to this eval frequency on last curriculum stage (0 = no switch)
    eval_games: int = 128
    eval_ema_only: bool = False  # if True, eval/ref_eval use only EMA weights (skip current)
    benchmark_seed: int = 12345  # repeatable maps for diagnostic (non-curriculum) evals
    expander_eval_every: int = 0  # 0 = disabled; evaluate vs competition/agents/expander_python
    expander_eval_games: int = 64 # total games, split evenly across player positions
    snapshot_eval_every: int = 0  # 0 = disabled; compare against fixed checkpoint snapshots
    snapshot_eval_games: int = 16 # games per seat, per snapshot (twice this many total)
    snapshot_eval_use_ema: bool = True  # benchmark the current run's EMA policy
    snapshot_eval_both: bool = False  # benchmark regular and EMA candidates
    snapshot_eval_both: bool = False  # benchmark regular and EMA candidates
    snapshot_eval_include_previous: bool = True  # also compare to the prior benchmark snapshot
    # Optionally retain a ladder of immutable EMA policies from this run.
    # Captures happen on snapshot-evaluation boundaries; 0 disables the ladder.
    snapshot_eval_self_history_every: int = 0
    snapshot_eval_self_history_size: int = 0
    snapshot_eval_checkpoints: Optional[list] = None  # checkpoints loaded with this config/network
    ckpt_every: int = 10

    # Local structured metrics (JSON Lines, independent of W&B)
    json_log_every: int = 1       # write training metrics every N iterations; 0 = eval events only
    json_log_path: str = ""       # default: <checkpoint_dir>/training.jsonl

    # Reference ELO eval during training
    ref_eval_every: int = 0          # 0 = disabled; run ref ELO eval every N iters
    ref_eval_games: int = 500        # games per side vs each reference
    ref_eval_dir: str = ""           # path to references folder (e.g. checkpoints/references/S)
    ref_eval_matrix: str = ""        # path to precomputed ref-ref JSON (auto: <ref_eval_dir>/ref_matrix.json)
    # Ref eval environment settings (explicit — no guessing from curriculum or ref configs)
    ref_eval_min_grid_size: Optional[int] = None
    ref_eval_max_grid_size: Optional[int] = None
    ref_eval_min_generals_distance: Optional[int] = None
    ref_eval_max_generals_distance: Optional[int] = None
    ref_eval_num_castles_min: Optional[int] = None
    ref_eval_num_castles_max: Optional[int] = None
    ref_eval_castle_val_min: Optional[int] = None
    ref_eval_castle_val_max: Optional[int] = None
    ref_eval_truncation: Optional[int] = None

    pool_size: int = 10_000
    reset_pool_every: int = 10
    save_every: int = 1000
    debug: bool = False

    # Curriculum (list of stage dicts, or None for no curriculum)
    curriculum: Optional[list] = None
    curriculum_start_stage: int = 0  # stage index to restore when resuming a checkpoint
    castle_val_min: int = 40
    castle_val_max: int = 51
    num_castles_min: int = 9
    num_castles_max: int = 11

    @property
    def num_actions(self):
        return 10 * self.pad_to * self.pad_to

    @property
    def curriculum_stages(self) -> Optional[List[CurriculumStage]]:
        """Parse curriculum list from YAML into CurriculumStage objects (order preserved)."""
        if not self.curriculum:
            return None
        known = {f.name for f in fields(CurriculumStage)}
        return [CurriculumStage(**{k: v for k, v in s.items() if k in known}) for s in self.curriculum]

    @property
    def league_opponent_specs(self) -> List[LeagueOpponentSpec]:
        """Parse and validate frozen-opponent entries from YAML."""
        if not self.league_opponents:
            return []
        known = {f.name for f in fields(LeagueOpponentSpec)}
        specs = []
        for index, raw in enumerate(self.league_opponents):
            if not isinstance(raw, dict):
                raise ValueError(
                    f"league_opponents[{index}] must be a mapping")
            unknown = set(raw) - known
            if unknown:
                raise ValueError(
                    f"league_opponents[{index}] has unknown keys: "
                    f"{sorted(unknown)}")
            spec = LeagueOpponentSpec(**raw)
            if not isinstance(spec.checkpoint, str) or not spec.checkpoint:
                raise ValueError(
                    f"league_opponents[{index}].checkpoint must be a path")
            if not isinstance(spec.config, str):
                raise ValueError(
                    f"league_opponents[{index}].config must be a path")
            if not isinstance(spec.name, str):
                raise ValueError(
                    f"league_opponents[{index}].name must be text")
            if not isinstance(spec.weight, (int, float)) or spec.weight <= 0:
                raise ValueError(
                    f"league_opponents[{index}].weight must be positive")
            specs.append(spec)
        return specs

    def __post_init__(self):
        # Coerce types — ruamel.yaml uses ScalarFloat/ScalarInt subtypes
        for f in fields(self):
            if f.name in ("curriculum",):
                continue
            val = getattr(self, f.name)
            if val is None:
                continue
            if f.type in (float, Optional[float]) and not isinstance(val, float):
                object.__setattr__(self, f.name, float(val))
            elif f.type in (int, Optional[int]) and not isinstance(val, int):
                object.__setattr__(self, f.name, int(val))

        self.validate()

    def validate(self) -> None:
        """Reject configurations that would produce invalid/empty updates."""
        if self.num_envs <= 0 or self.num_steps <= 0:
            raise ValueError("num_envs and num_steps must both be positive")
        if self.minibatch_size <= 0:
            raise ValueError("minibatch_size must be positive")
        if not 0.0 < self.adv_top_frac <= 1.0:
            raise ValueError("adv_top_frac must be in the interval (0, 1]")
        if self.adv_selection not in ("signed", "absolute"):
            raise ValueError(
                "adv_selection must be either 'signed' or 'absolute'")
        if self.lr_optimizer_step_offset < -1:
            raise ValueError("lr_optimizer_step_offset must be -1 or non-negative")
        if self.ent_schedule_offset < 0:
            raise ValueError("ent_schedule_offset must be non-negative")
        if self.conv_dim <= 0:
            raise ValueError("conv_dim must be positive")
        if self.conv_dim <= 0:
            raise ValueError("conv_dim must be positive")

        # Self-play contributes both seats on each device. V2 performs one
        # full-distribution critic pass, so silently dropping a partial final
        # minibatch would bias the state distribution again.
        rollout_seats = 1 if self.league_enabled else 2
        per_device_total = self.num_steps * rollout_seats * self.num_envs
        if per_device_total % self.minibatch_size != 0:
            raise ValueError(
                f"num_steps * {rollout_seats} * num_envs must be divisible by "
                f"minibatch_size (got {per_device_total} and "
                f"{self.minibatch_size})"
            )
        policy_samples = int(per_device_total * self.adv_top_frac)
        policy_samples = (
            policy_samples // self.minibatch_size
        ) * self.minibatch_size
        if policy_samples == 0:
            raise ValueError(
                "adv_top_frac retains fewer than one complete minibatch; "
                f"increase it to at least "
                f"{self.minibatch_size / per_device_total:.6g}"
            )

        if self.value_loss not in ("mse", "ce"):
            raise ValueError("value_loss must be either 'mse' or 'ce'")
        if self.snapshot_eval_self_history_every < 0:
            raise ValueError(
                "snapshot_eval_self_history_every must be non-negative")
        if self.snapshot_eval_self_history_size < 0:
            raise ValueError(
                "snapshot_eval_self_history_size must be non-negative")
        if (
            self.snapshot_eval_self_history_every > 0
            and self.snapshot_eval_self_history_size == 0
        ):
            raise ValueError(
                "snapshot_eval_self_history_size must be positive when "
                "self-history capture is enabled")
        if self.value_loss == "ce":
            if self.num_bins < 2:
                raise ValueError("num_bins must be at least 2 for CE value loss")
            if self.v_min >= self.v_max:
                raise ValueError("v_min must be smaller than v_max")
            if self.hl_sigma <= 0:
                raise ValueError("hl_sigma must be positive")

        if self.league_self_play_weight < 0:
            raise ValueError("league_self_play_weight must be non-negative")
        if self.league_opponent_switch_every <= 0:
            raise ValueError("league_opponent_switch_every must be positive")
        if self.league_frozen_warmup_iters < 0:
            raise ValueError("league_frozen_warmup_iters must be non-negative")
        if self.league_frozen_ramp_iters < 0:
            raise ValueError("league_frozen_ramp_iters must be non-negative")
        specs = self.league_opponent_specs
        if self.league_enabled and not specs and self.league_self_play_weight == 0:
            raise ValueError(
                "league training needs self-play weight or a frozen opponent")
        if (
            self.league_enabled
            and specs
            and (
                self.league_frozen_warmup_iters > 0
                or self.league_frozen_ramp_iters > 0
            )
            and self.league_self_play_weight == 0
        ):
            raise ValueError(
                "league frozen warmup/ramp requires positive self-play weight")

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        yaml = YAML(typ="safe")
        with open(path) as f:
            data = yaml.load(f)
        # Historical configs used "cities" for what the competition rules
        # call castles. Translate them at the loading boundary so old saved
        # checkpoint configs remain usable without carrying the misnomer
        # through the codebase.
        legacy_names = {
            "num_cities_min": "num_castles_min",
            "num_cities_max": "num_castles_max",
            "ref_eval_num_cities_min": "ref_eval_num_castles_min",
            "ref_eval_num_cities_max": "ref_eval_num_castles_max",
        }
        for old, new in legacy_names.items():
            if old in data and new not in data:
                data[new] = data.pop(old)
        if data.get("curriculum"):
            for stage in data["curriculum"]:
                for old, new in legacy_names.items():
                    if old in stage and new not in stage:
                        stage[new] = stage.pop(old)
        # League paths travel with their YAML instead of depending on the
        # shell's current directory. Absolute paths remain untouched.
        config_dir = os.path.dirname(os.path.abspath(path))
        for opponent in data.get("league_opponents") or []:
            if not isinstance(opponent, dict):
                continue
            for key in ("checkpoint", "config"):
                value = opponent.get(key)
                if value and isinstance(value, str) and not os.path.isabs(value):
                    opponent[key] = os.path.normpath(
                        os.path.join(config_dir, value))
        # Snapshot evaluation also accepts architecture-aware mappings with
        # checkpoint/config/name, alongside legacy same-architecture strings.
        for snapshot in data.get("snapshot_eval_checkpoints") or []:
            if not isinstance(snapshot, dict):
                continue
            for key in ("checkpoint", "config"):
                value = snapshot.get(key)
                if value and isinstance(value, str) and not os.path.isabs(value):
                    snapshot[key] = os.path.normpath(
                        os.path.join(config_dir, value))
        # Snapshot evaluation also accepts architecture-aware mappings with
        # checkpoint/config/name, alongside legacy same-architecture strings.
        for snapshot in data.get("snapshot_eval_checkpoints") or []:
            if not isinstance(snapshot, dict):
                continue
            for key in ("checkpoint", "config"):
                value = snapshot.get(key)
                if value and isinstance(value, str) and not os.path.isabs(value):
                    snapshot[key] = os.path.normpath(
                        os.path.join(config_dir, value))
        known = {f.name for f in fields(cls)}
        unknown = [k for k in data if k not in known]
        if unknown:
            print(f"WARNING: ignoring unknown config keys in {path}: {unknown}")
        return cls(**{k: v for k, v in data.items() if k in known})

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}
