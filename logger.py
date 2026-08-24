"""Local JSONL and optional Weights & Biases logging for PPO training."""

import json
import math
import os
import time

try:
    import wandb
except ImportError:
    wandb = None


class Logger:
    """Logs scalar metrics to Weights & Biases.

    Logging is optional: pass project=None or omit wandb_token (e.g. no token
    file present) to run console-only.
    """

    def __init__(self, project: str | None, wandb_token: str | None = None,
                 hparams: dict | None = None, tags: list[str] | None = None,
                 run_name: str | None = None, json_path: str | None = None,
                 json_log_every: int = 1):
        self.json_path = json_path
        self.json_log_every = json_log_every
        self.run_name = run_name
        if self.json_path:
            parent = os.path.dirname(self.json_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._write_json({
                "type": "run_start",
                "time": time.time(),
                "run_name": run_name,
                "config": hparams or {},
            })
        if project is not None and wandb_token is not None and wandb is not None:
            wandb.login(key=wandb_token)
            self.wb_run = wandb.init(
                project=project.split("/")[-1] if "/" in project else project,
                name=run_name,
                config=hparams or {},
                tags=tags,
            )
        else:
            self.wb_run = None

    @staticmethod
    def _scalar(value):
        value = float(value)
        return value if math.isfinite(value) else None

    def _write_json(self, record: dict):
        with open(self.json_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")

    def log(self, step: int, metrics: dict, event: str = "metrics", force_json: bool = False):
        """Log scalar metrics at the given training iteration."""
        clean = {k: self._scalar(v) for k, v in metrics.items()}
        if self.wb_run is not None:
            self.wb_run.log(clean, step=step)
        should_write = bool(self.json_path) and (
            force_json or (self.json_log_every > 0 and step % self.json_log_every == 0)
        )
        if should_write:
            self._write_json({
                "type": event,
                "time": time.time(),
                "run_name": self.run_name,
                "iteration": step,
                "metrics": clean,
            })

    def log_eval(self, step: int, wins: int, losses: int, draws: int, total: int):
        """Log evaluation win/draw rates."""
        wr = wins / max(total, 1)
        dr = draws / max(total, 1)
        self.log(step, {
            "eval/wins": wins, "eval/losses": losses, "eval/draws": draws,
            "eval/finished": total, "eval/win_rate": wr, "eval/draw_rate": dr,
        }, event="evaluation", force_json=True)

    def finish(self):
        """Stop the W&B run."""
        if self.json_path:
            self._write_json({
                "type": "run_end", "time": time.time(), "run_name": self.run_name,
            })
        if self.wb_run is not None:
            self.wb_run.finish()
