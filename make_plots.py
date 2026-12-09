"""Re-draw every plot from an existing results.json (no retraining):  python make_plots.py"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from optimizer_survey.plotting import (
    plot_accuracy_comparison,
    plot_optimizer_comparison,
    plot_train_vs_validation_cost,
)


def main(results_dir="results"):
    results_dir = Path(results_dir)
    with open(results_dir / "results.json") as results_file:
        results = json.load(results_file)
    runs = results["optimizers"]

    for name, run in runs.items():
        plot_train_vs_validation_cost(
            run["train_costs"],
            run["validation_costs"],
            name,
            save_path=results_dir / f"cost_{name.lower()}.png",
        )
    train_costs = {name: run["train_costs"] for name, run in runs.items()}
    plot_optimizer_comparison(train_costs, save_path=results_dir / "cost_comparison.png")
    plot_optimizer_comparison(
        train_costs, y_limits=(0, 3), save_path=results_dir / "cost_comparison_zoom.png"
    )
    plot_accuracy_comparison(
        {name: run["accuracy"] for name, run in runs.items()},
        save_path=results_dir / "accuracy_comparison.png",
    )
    print(f"Plots written to {results_dir}/")


if __name__ == "__main__":
    main(*sys.argv[1:2])
