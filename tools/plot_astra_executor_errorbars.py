"""Plot the specified Astra success rates and error-bar bounds."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    models = ["GPT-6 Astra\nMedium", "GPT-6.2 Astra\nMedium", "GPT-6.2 Astra\nMax"]
    episode_count = 300
    # Each tuple gives the success count and the lower and upper errors in percentage points.
    learned = [(193, 3, 3), (220, 1.88, 1.85), (256, 2, 5 / 3)]
    geometry = [(195, 3.5, 3.5), (218, 2.5, 2.5), (254, 3, 7 / 3)]

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(10.2, 5.25), layout="constrained")
    fig.suptitle("Model and executor comparison", fontsize=18, fontweight="bold")
    for offset, label, color, values in [
        (-0.17, "Learned", "#25658f", learned),
        (0.17, "Geometry", "#2f876f", geometry),
    ]:
        positions = [index + offset for index in range(len(models))]
        successes, lower_errors, upper_errors = zip(*values)
        rates = [100 * count / episode_count for count in successes]
        ax.errorbar(positions, rates, yerr=[lower_errors, upper_errors], fmt="o-", color=color, label=label,
                    markersize=7, capsize=5, elinewidth=1.7, zorder=3)
        for position, rate in zip(positions, rates):
            ax.annotate(f"{rate:.2f}%", (position, rate), xytext=(9, -4),
                        textcoords="offset points", ha="left", va="center")

    ax.set(ylabel="Success rate (SR)", ylim=(55, 90), xlim=(-0.56, 2.56))
    ax.set_xticks(range(len(models)), models)
    ax.set_yticks(range(55, 91, 5))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.grid(axis="y", alpha=0.23, zorder=0)
    ax.legend(loc="upper center", ncols=2, frameon=False)

    output = Path(__file__).resolve().parents[1] / "runs/analysis/astra-executor-comparison-errorbars.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=210)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
