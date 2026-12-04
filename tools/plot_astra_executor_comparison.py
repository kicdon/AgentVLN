"""Plot the six historical Astra and executor success rates."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


def row_index(lines, split):
    rows = [row for row in map(json.loads, lines) if row["split"] == split]
    indexed = {row["episode_id"]: row for row in rows}
    if len(indexed) != len(rows) or any(row["completion_state"] != "complete" for row in rows):
        raise ValueError(f"Duplicate or incomplete rows in {split}")
    return indexed


def read_validation(directory):
    with (directory / "episode_metrics.jsonl").open(encoding="utf-8") as stream:
        return row_index(stream, "val_unseen")


def read_test(archive_path):
    with ZipFile(archive_path) as archive, archive.open("episode_metrics.jsonl") as stream:
        return row_index(stream, "test")


def success(row):
    return row["success"] == 1 and row["adjusted_collision_count"] == 0


def count(rows, ids):
    return sum(success(rows[eid]) for eid in ids), len(ids)


def historical_counts(runs, history):
    max_learned = read_validation(runs / "val-unseen-100-learned-max-w64-20261204-140052-ywq8ioel")
    medium_learned = read_validation(runs / "val-unseen-200-learned-w32-20261203-235908-xpjfllyf")
    medium_geometry = read_validation(runs / "val-unseen-200-geometry-w32-20261203-221249-ma4mnuvn")
    val_ids = max_learned.keys()
    if len(val_ids) != 100 or not (val_ids <= medium_learned.keys() and val_ids <= medium_geometry.keys()):
        raise ValueError("Expected the same 100 validation episode IDs in all three runs")

    test_first = read_test(history / "scoring_result-full.zip")
    test_rerun = read_test(history / "scoring_result-max-rerun.zip")
    if len(test_first) != 3408 or test_first.keys() != test_rerun.keys():
        raise ValueError("Expected two complete scores for the same test episodes")
    new_actions = {eid for eid in test_first if test_first[eid]["actions"] != test_rerun[eid]["actions"]}
    if len(new_actions) != 904 or any(success(test_first[eid]) for eid in new_actions):
        raise ValueError("Expected 904 test action replacements from first-round failures")

    # The first pair comes from the archived 20-episode official replay summary.
    learned = [(5, 20), count(medium_learned, val_ids), count(max_learned, val_ids)]
    geometry = [(13, 20), count(medium_geometry, val_ids), count(test_rerun, new_actions)]
    return learned, geometry


def draw(learned, geometry, output):
    blue, green, hatched = "#25658f", "#2f876f", "#dfece7"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(10.2, 5.25), layout="constrained")
    fig.suptitle("Model and executor comparison", fontsize=18, fontweight="bold")
    for offset, values, color in [(-0.17, learned, blue), (0.17, geometry, green)]:
        for index, (passed, total) in enumerate(values):
            position = index + offset
            rate = 100 * passed / total
            is_test_rerun = offset > 0 and index == 2
            ax.bar(position, rate, width=0.31, color=hatched if is_test_rerun else color,
                   edgecolor=color, hatch="///" if is_test_rerun else None, zorder=3)
            ax.annotate(f"{rate:.2f}%\n{passed} / {total}", (position, rate),
                        xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set(ylabel=" success rate (SR)", ylim=(0, 105), xlim=(-0.56, 2.56))
    ax.set_xticks([0, 1, 2], ["GPT-6 Astra\nMedium", "GPT-6.2 Astra\nMedium", "GPT-6.2 Astra\nMax"])
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.grid(axis="y", alpha=0.23, zorder=0)
    ax.legend(handles=[
        Patch(facecolor=blue, label="Learned"),
        Patch(facecolor=green, label="Geometry"),
    ], loc="upper center", ncols=3, frameon=False, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    parser.add_argument("--test-results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.runs_dir / "analysis" / "astra-executor-comparison.png"
    learned, geometry = historical_counts(args.runs_dir, args.test_results_dir)
    draw(learned, geometry, output)
    print(output.resolve())


if __name__ == "__main__":
    main()
