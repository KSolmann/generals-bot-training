#!/usr/bin/env python3
"""Serve a dependency-free live dashboard for an AverageJoe training JSONL.

The server is read-only. It never imports JAX and can safely run beside the
trainer with /usr/bin/python3.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = (
    ROOT
    / "checkpoints"
    / "competition_9m_abs25_selfplay_resume34250"
    / "training.jsonl"
)
HTML_PATH = Path(__file__).with_name("live_dashboard.html")
MAX_POINTS_PER_SERIES = 1500

EXACT_SERIES = {
    "eval/win_rate",
    "eval/draw_rate",
    "expander_eval/win_rate",
    "train/entropy",
    "train/n_actions",
    "train/approx_kl",
    "train/clip_fraction",
    "train/explained_variance",
    "train/mc_explained_variance",
    "train/actor_grad_norm",
    "train/critic_grad_norm",
    "train/grad_norm",
    "train/lr",
    "train/iteration_seconds",
    "train/rollout_seconds",
    "train/ppo_seconds",
    "train/sps",
    "train/mean_owned_castles",
    "train/build_action_rate",
    "train/build_opportunity_rate",
    "train/build_given_opportunity",
    "train/mean_ep_length",
    "train/curriculum_stage",
}


def _finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _keep_series(key: str) -> bool:
    return key in EXACT_SERIES or (
        key.startswith("snapshot_eval/")
        and (key.endswith("/score") or key.endswith("/decisive_win_rate"))
    )


def _downsample(points, limit=MAX_POINTS_PER_SERIES):
    if len(points) <= limit:
        return points
    stride = math.ceil(len(points) / limit)
    sampled = points[::stride]
    if sampled[-1] != points[-1]:
        sampled.append(points[-1])
    return sampled


class JsonlSnapshot:
    def __init__(self, path: Path):
        self.path = path
        self._signature = None
        self._payload = None
        self._lock = threading.Lock()

    def get(self):
        with self._lock:
            try:
                stat = self.path.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
            except FileNotFoundError:
                return {
                    "waiting": True,
                    "source": str(self.path),
                    "message": "Waiting for training.jsonl to be created",
                    "server_time": time.time(),
                }
            if signature != self._signature:
                self._payload = self._parse(stat)
                self._signature = signature
            payload = dict(self._payload)
            payload["server_time"] = time.time()
            return payload

    def _parse(self, stat):
        config = {}
        run_name = self.path.parent.name
        series = {}
        latest = {}
        snapshot_rows = []
        evaluation_rows = []
        records = 0
        parse_errors = 0
        last_iteration = 0
        current_stage = 0

        with self.path.open("r", encoding="utf-8") as stream:
            for raw_line in stream:
                try:
                    record = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # A final partial line is normal while the trainer appends.
                    parse_errors += 1
                    continue
                records += 1
                if record.get("run_name"):
                    run_name = record["run_name"]
                if record.get("type") == "run_start":
                    config = record.get("config") or config
                    current_stage = int(config.get("curriculum_start_stage", 0))
                iteration = record.get("iteration")
                metrics = record.get("metrics") or {}
                if not isinstance(iteration, (int, float)):
                    continue
                iteration = int(iteration)
                last_iteration = max(last_iteration, iteration)
                for key, value in metrics.items():
                    if not _finite_number(value):
                        continue
                    latest[key] = [iteration, float(value)]
                    if _keep_series(key):
                        series.setdefault(key, []).append(
                            [iteration, float(value)])
                if record.get("type") in ("evaluation", "expander_evaluation"):
                    prefix = (
                        "eval/" if record["type"] == "evaluation"
                        else "expander_eval/"
                    )
                    wins = metrics.get(prefix + "wins")
                    losses = metrics.get(prefix + "losses")
                    draws = metrics.get(prefix + "draws")
                    if all(_finite_number(x) for x in (wins, losses, draws)):
                        total = float(wins + losses + draws)
                        if total > 0:
                            evaluation_rows.append({
                                "iteration": iteration,
                                "opponent": (
                                    "random" if record["type"] == "evaluation"
                                    else "expander"
                                ),
                                "distribution": (
                                    "curriculum" if record["type"] == "evaluation"
                                    else "fixed_tournament"
                                ),
                                "candidate": "current_non_ema",
                                "stage": current_stage,
                                "wins": float(wins),
                                "losses": float(losses),
                                "draws": float(draws),
                                "win_fraction": float(wins) / total,
                                "loss_fraction": float(losses) / total,
                                "draw_fraction": float(draws) / total,
                                "score": (float(wins) + 0.5 * float(draws)) / total,
                            })
                if record.get("type") == "snapshot_evaluation":
                    scores = {}
                    results = {}
                    for key, value in metrics.items():
                        if not key.startswith("snapshot_eval/") or not _finite_number(value):
                            continue
                        remainder = key.removeprefix("snapshot_eval/")
                        if "/" not in remainder:
                            continue
                        opponent, field = remainder.rsplit("/", 1)
                        results.setdefault(opponent, {})[field] = float(value)
                        if field == "score":
                            scores[opponent] = float(value)
                    if scores:
                        snapshot_rows.append({
                            "iteration": iteration,
                            "scores": scores,
                            "results": results,
                        })
                if record.get("type") == "curriculum_stage":
                    stage = metrics.get("curriculum/stage")
                    if _finite_number(stage):
                        current_stage = int(stage)

        recent_iteration_times = [
            value for _, value in series.get("train/iteration_seconds", [])[-100:]
        ]
        seconds_per_iteration = (
            statistics.median(recent_iteration_times)
            if recent_iteration_times else None
        )
        target_iteration = config.get("num_iters")
        eta_seconds = None
        if _finite_number(target_iteration) and seconds_per_iteration is not None:
            eta_seconds = max(
                float(target_iteration) - last_iteration, 0.0
            ) * seconds_per_iteration

        return {
            "waiting": False,
            "source": str(self.path),
            "run_name": run_name,
            "modified_time": stat.st_mtime,
            "records": records,
            "parse_errors": parse_errors,
            "last_iteration": last_iteration,
            "target_iteration": target_iteration,
            "seconds_per_iteration": seconds_per_iteration,
            "eta_seconds": eta_seconds,
            "config": config,
            "latest": latest,
            "series": {
                key: _downsample(points) for key, points in series.items()
            },
            "evaluation_rows": evaluation_rows,
            "snapshot_rows": snapshot_rows,
        }


class DashboardHandler(BaseHTTPRequestHandler):
    snapshot: JsonlSnapshot

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/data":
            self._send_json(self.snapshot.get())
        elif path in ("/", "/index.html"):
            try:
                body = HTML_PATH.read_bytes()
            except FileNotFoundError:
                self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Dashboard HTML missing")
                return
            self._send(body, "text/html; charset=utf-8")
        elif path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _send_json(self, payload):
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        self._send(body, "application/json")

    def _send(self, body: bytes, content_type: str):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Keep the terminal quiet while the browser polls every few seconds.
        return


def parse_args():
    parser = argparse.ArgumentParser(
        description="Live read-only dashboard for AverageJoe training.jsonl")
    parser.add_argument(
        "jsonl", nargs="?", type=Path, default=DEFAULT_LOG,
        help=f"training JSONL (default: {DEFAULT_LOG})")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main():
    args = parse_args()
    source = args.jsonl.expanduser().resolve()
    DashboardHandler.snapshot = JsonlSnapshot(source)
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"AverageJoe live dashboard: http://{args.host}:{args.port}")
    print(f"Watching: {source}")
    print("Press Ctrl-C to stop the dashboard (training is unaffected).")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
