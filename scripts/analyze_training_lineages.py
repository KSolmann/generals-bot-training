"""Compare the historical 8M run with the selected V2 checkpoint lineage."""

import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OLD_8M = [
    (ROOT.parent / "averagejoe_training/checkpoints/competition_8m_magnet_50k", 0, 500),
    (ROOT.parent / "averagejoe_training/checkpoints/competition_8m_magnet_50k_resume500", 500, 6500),
    (ROOT.parent / "averagejoe_training/checkpoints/competition_8m_magnet_50k_resume6500", 6500, 9000),
    (ROOT.parent / "averagejoe_training/checkpoints/competition_8m_magnet_50k_resume9000", 9000, 25500),
    (ROOT.parent / "averagejoe_training/checkpoints/competition_8m_castle_specialist_25500", 25500, 100_000),
]

V2 = [
    (ROOT / "checkpoints/competition_v2_9m_league_50k", 0, 3500),
    (ROOT / "checkpoints/competition_v2_9m_league_50k_resume3500_env96", 3500, 8250),
    (ROOT / "checkpoints/competition_v2_9m_signedtop25_resume8250", 8250, 11500),
    (ROOT / "checkpoints/competition_v2_9m_signedtop25_lr4em5_resume11500", 11500, 12500),
    (ROOT / "checkpoints/competition_9m_signedtop25_lr4em5_resume12500", 12500, 15000),
    (ROOT / "checkpoints/competition_9m_signedtop25_selfplay_resume15000", 15000, 17000),
    (ROOT / "checkpoints/competition_9m_signedtop25_smoothleague_resume17000", 17000, 20000),
    (ROOT / "checkpoints/competition_9m_snapshotleague_resume20000", 20000, 21000),
    (ROOT / "checkpoints/competition_9m_snapshotleague_cleanblocks_resume21000", 21000, 23000),
    (ROOT / "checkpoints/competition_9m_selfsnapshots_resume23000", 23000, 100_000),
]


def load_lineage(specification):
    rows = []
    for directory, offset, end in specification:
        with (directory / "training.jsonl").open() as stream:
            for line in stream:
                record = json.loads(line)
                if "iteration" not in record:
                    continue
                global_iteration = offset + record["iteration"]
                if offset <= global_iteration < end:
                    rows.append((global_iteration, record))
    return rows


def nearest(rows, event, key, iteration):
    candidates = [
        (abs(global_iteration - iteration), global_iteration, record["metrics"][key])
        for global_iteration, record in rows
        if record.get("type") == event and key in record.get("metrics", {})
    ]
    return min(candidates)[1:] if candidates else (None, None)


def window_mean(rows, key, iteration, radius=250):
    values = []
    for global_iteration, record in rows:
        value = record.get("metrics", {}).get(key)
        if (
            record.get("type") == "metrics"
            and iteration - radius <= global_iteration <= iteration + radius
            and isinstance(value, (int, float))
            and abs(value) < 1000
        ):
            values.append(value)
    return statistics.fmean(values) if values else float("nan")


def main():
    lineages = [("old8m", load_lineage(OLD_8M)), ("v2", load_lineage(V2))]
    print("model global random expander entropy n_actions KL MC_EV")
    for name, rows in lineages:
        for iteration in (
            2000, 4000, 6000, 8000, 9000, 10000, 12000, 15000,
            17000, 20000, 23000, 25500, 27000, 30000,
        ):
            random_iteration, random_rate = nearest(
                rows, "evaluation", "eval/win_rate", iteration)
            expander_iteration, expander_rate = nearest(
                rows, "expander_evaluation", "expander_eval/win_rate", iteration)
            if random_iteration is None:
                continue
            print(
                name,
                iteration,
                f"random@{random_iteration}={random_rate:.3f}",
                f"expander@{expander_iteration}={expander_rate:.3f}",
                f"entropy={window_mean(rows, 'train/entropy', iteration):.3f}",
                f"n_actions={window_mean(rows, 'train/n_actions', iteration):.3f}",
                f"KL={window_mean(rows, 'train/approx_kl', iteration):.4f}",
                f"MC_EV={window_mean(rows, 'train/mc_explained_variance', iteration):.3f}",
            )

    old_states_per_iteration = 128 * 128 * 2
    v2_learner_states = (
        15_000 * 96 * 128
        + 2_000 * 96 * 128 * 2
        + 13_500 * 96 * 128
    )
    print()
    print(f"V2 learner states through 30.5k: {v2_learner_states:,}")
    print(
        "Equivalent old-8M iterations by learner states: "
        f"{v2_learner_states / old_states_per_iteration:,.1f}"
    )
    print(f"Old-8M learner states through 30.5k: {30_500 * old_states_per_iteration:,}")


if __name__ == "__main__":
    main()
