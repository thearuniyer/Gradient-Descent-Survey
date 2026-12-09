"""Run the full optimizer comparison and save results (JSON) and plots (PNG)."""

import json
import time
from pathlib import Path

from .config import (
    DECAY_RATES,
    LAYER_SIZES,
    LEARNING_RATE,
    NUM_ITERATIONS,
    OPTIMIZER_RUN_ORDER,
    SHARE_OPTIMIZER_STATE_ACROSS_RUNS,
)
from .data import prepare_datasets
from .plotting import (
    plot_accuracy_comparison,
    plot_optimizer_comparison,
    plot_sample_images,
    plot_train_vs_validation_cost,
)
from .training import accuracy_percent, train_network


def run_experiment(
    data_dir="data",
    output_dir="results",
    num_iterations=NUM_ITERATIONS,
    learning_rate=LEARNING_RATE,
    optimizer_names=tuple(OPTIMIZER_RUN_ORDER),
    share_optimizer_state=SHARE_OPTIMIZER_STATE_ACROSS_RUNS,
    train_val_per_class=None,
    test_per_class=None,
    validation_size=None,
    make_plots=True,
):
    """Train one network per optimizer (same init, same data) and record costs and accuracies.

    Results are written to ``<output_dir>/results.json`` after every optimizer, so a long run
    can be inspected before it finishes. Returns the results dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_kwargs = {}
    if train_val_per_class is not None:
        dataset_kwargs["train_val_per_class"] = train_val_per_class
    if test_per_class is not None:
        dataset_kwargs["test_per_class"] = test_per_class
    if validation_size is not None:
        dataset_kwargs["validation_size"] = validation_size
    datasets = prepare_datasets(data_dir=data_dir, **dataset_kwargs)

    if make_plots:
        plot_sample_images(
            datasets.train_features, datasets.train_labels, save_path=output_dir / "sample_images.png"
        )

    results = {
        "settings": {
            "layer_sizes": LAYER_SIZES,
            "learning_rate": learning_rate,
            "num_iterations": num_iterations,
            "run_order": list(optimizer_names),
            "decay_rates": DECAY_RATES,
            "share_optimizer_state_across_runs": share_optimizer_state,
            "num_train": int(datasets.train_features.shape[1]),
            "num_validation": int(datasets.validation_features.shape[1]),
            "num_test": int(datasets.test_features.shape[1]),
        },
        "optimizers": {},
    }

    shared_state = {}
    for optimizer_name in optimizer_names:
        print(f"=== {optimizer_name} ===", flush=True)
        started = time.time()
        train_costs, validation_costs, parameters = train_network(
            datasets.train_features,
            datasets.train_labels,
            datasets.validation_features,
            datasets.validation_labels,
            LAYER_SIZES,
            num_iterations=num_iterations,
            learning_rate=learning_rate,
            decay_rate=DECAY_RATES[optimizer_name],
            optimizer_name=optimizer_name,
            optimizer_state=shared_state if share_optimizer_state else None,
        )
        accuracy = {
            "train": float(accuracy_percent(datasets.train_features, datasets.train_labels, parameters)),
            "validation": float(
                accuracy_percent(datasets.validation_features, datasets.validation_labels, parameters)
            ),
            "test": float(accuracy_percent(datasets.test_features, datasets.test_labels, parameters)),
        }
        print(
            "Accuracy - train {train:0.3f} %, validation {validation:0.3f} %, test {test:0.3f} %".format(
                **accuracy
            ),
            flush=True,
        )
        results["optimizers"][optimizer_name] = {
            "accuracy": accuracy,
            "final_train_cost": float(train_costs[-1]),
            "final_validation_cost": float(validation_costs[-1]),
            "train_costs": [float(cost) for cost in train_costs],
            "validation_costs": [float(cost) for cost in validation_costs],
            "seconds": round(time.time() - started, 1),
        }
        with open(output_dir / "results.json", "w") as results_file:
            json.dump(results, results_file)

        if make_plots:
            plot_train_vs_validation_cost(
                train_costs,
                validation_costs,
                optimizer_name,
                save_path=output_dir / f"cost_{optimizer_name.lower()}.png",
            )

    if make_plots:
        train_costs_by_optimizer = {
            name: data["train_costs"] for name, data in results["optimizers"].items()
        }
        plot_optimizer_comparison(train_costs_by_optimizer, save_path=output_dir / "cost_comparison.png")
        plot_optimizer_comparison(
            train_costs_by_optimizer, y_limits=(0, 3), save_path=output_dir / "cost_comparison_zoom.png"
        )
        plot_accuracy_comparison(
            {name: data["accuracy"] for name, data in results["optimizers"].items()},
            save_path=output_dir / "accuracy_comparison.png",
        )
    return results
