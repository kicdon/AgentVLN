"""Plot paired HA-VLN test success rates before and after a failure-only rerun."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def read_test_scores(path):
    scores = {}
    with ZipFile(path) as archive, archive.open("episode_metrics.jsonl") as stream:
        for row in map(json.loads, stream):
            if row["split"] != "test":
                continue
            eid = row["episode_id"]
            if eid in scores or row["completion_state"] != "complete":
                raise ValueError(f"{path}: duplicate or incomplete test episode {eid}")
            scores[eid] = (row["success"] == 1 and row["adjusted_collision_count"] == 0, row["actions"])
    return scores


def trajectory_totals(dataset, first, rerun):
    counts = defaultdict(lambda: [0, 0, 0])
    changed = rerun_successes = 0
    for episode in dataset:
        eid = str(episode["episode_id"])
        before, first_actions = first[eid]
        after, rerun_actions = rerun[eid]
        if first_actions != rerun_actions:
            if before:
                raise ValueError(f"Rerun replaced the actions of successful episode {eid}")
            changed += 1
            rerun_successes += after
        group = counts[episode["scene_id"], episode["trajectory_id"]]
        group[0] += 1
        group[1] += before
        group[2] += after
    return np.array(list(counts.values())), changed, rerun_successes


def bootstrap_rates(groups, draws=10_000, seed=2026):
    rng = np.random.default_rng(seed)
    rates = np.empty((draws, 2))
    for start in range(0, draws, 256):
        size = min(256, draws - start)
        sample = rng.integers(len(groups), size=(size, len(groups)))
        totals = groups[sample].sum(axis=1)
        rates[start:start + size] = 100 * totals[:, 1:] / totals[:, :1]
    return rates


def draw(output, executor, groups, changed, rerun_successes):
    count, *successes = groups.sum(axis=0)
    values = 100 * np.array(successes) / count
    boot = bootstrap_rates(groups)
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
    gains = boot[:, 1] - boot[:, 0]
    gain = values[1] - values[0]
    gain_low, gain_high = np.quantile(gains, [0.025, 0.975])
    gain_variance = gains.var(ddof=1)

    fig, (rate_ax, gain_ax) = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    fig.suptitle("Multi-round Reasoning", fontsize=18, fontweight="bold")
    rate_ax.errorbar(
        [1, 2], values, yerr=[values - lower, upper - values],
        color="#175a84", fmt="o-", ms=8, lw=2.2, capsize=6, zorder=3,
    )
    for round_no, success, value, ceiling in zip((1, 2), successes, values, upper):
        rate_ax.annotate(
            f"{value:.2f}%\n{success:,} / {count:,}", (round_no, ceiling),
            xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10,
        )
    rate_ax.set(xlim=(0.66, 2.34), ylim=(min(lower) - 3, max(upper) + 6),
                ylabel="success rate (SR)")
    rate_ax.set_xticks([1, 2], ["Round 1 · Medium reasoning",
                                f"Round 2 · Max rerun failed episodes"])
    rate_ax.yaxis.set_major_formatter(PercentFormatter())
    rate_ax.grid(axis="y", alpha=0.25)

    gain_ax.set_title("Paired gain across reference trajectories", loc="left")
    gain_ax.axvspan(gain_low, gain_high, color="#d9eee7", zorder=0)
    gain_ax.hist(gains, bins=34, color="#479681", edgecolor="white", linewidth=0.4)
    gain_ax.axvline(gain, color="#154639", linestyle="--", linewidth=1.7)
    gain_ax.set(xlabel="Change in SR (percentage points)", ylabel="Bootstrap draws")
    gain_ax.text(
        0.97, 0.95, f"Observed gain: {gain:+.2f} pp\n"
        f"95% CI: {gain_low:.2f} to {gain_high:.2f} pp\n"
        f"Variance: {gain_variance:.2f} pp²",
        transform=gain_ax.transAxes, ha="right", va="top", fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#c9d5d2"},
    )
    fig.supxlabel(
        f"gpt-6.2-astra · {count - successes[0]:,} eligible failures · "
        f"{rerun_successes:,} of {changed:,} updated episodes succeeded · "
        f"95% intervals from 10,000 paired bootstrap draws over {len(groups):,} trajectories",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=210)
    plt.close(fig)

    for round_no, success, rate, lo, hi in zip((1, 2), successes, values, lower, upper):
        print(f"Round {round_no}: {success}/{count} ({rate:.4f}%), 95% CI [{lo:.4f}, {hi:.4f}]%")
    print(f"Max replacements: {changed}/{count - successes[0]}, {rerun_successes} succeeded")
    print(f"Paired gain: {gain:+.4f} pp, 95% CI [{gain_low:.4f}, {gain_high:.4f}] pp, "
          f"SD {gain_variance ** 0.5:.4f} pp, variance {gain_variance:.4f} pp²")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medium", type=Path, required=True)
    parser.add_argument("--max-rerun", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="HA-R2R test.json.gz")
    parser.add_argument("--executor", choices=("geometry", "learned"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with gzip.open(args.dataset, "rt", encoding="utf-8") as stream:
        dataset = json.load(stream)["episodes"]
    first = read_test_scores(args.medium)
    rerun = read_test_scores(args.max_rerun)
    ids = {str(episode["episode_id"]) for episode in dataset}
    if not ids or len(ids) != len(dataset) or first.keys() != ids or rerun.keys() != ids:
        parser.error("Both scoring archives must cover the same complete test dataset")
    groups, changed, rerun_successes = trajectory_totals(dataset, first, rerun)
    draw(args.output, args.executor, groups, changed, rerun_successes)


if __name__ == "__main__":
    main()
