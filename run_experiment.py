"""Command-line entry point:  python run_experiment.py [--iterations N] [--quick]"""

import argparse

import matplotlib

matplotlib.use("Agg")  # write PNGs without needing a display

from optimizer_survey.config import NUM_ITERATIONS
from optimizer_survey.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Compare six optimizers on Fashion-MNIST.")
    parser.add_argument("--data-dir", default="data", help="folder with the four IDX files")
    parser.add_argument("--output-dir", default="results", help="where results.json and plots go")
    parser.add_argument("--iterations", type=int, default=NUM_ITERATIONS)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="tiny smoke-test configuration (30 images per class, 20 iterations)",
    )
    arguments = parser.parse_args()

    if arguments.quick:
        run_experiment(
            data_dir=arguments.data_dir,
            output_dir=arguments.output_dir,
            num_iterations=min(arguments.iterations, 20),
            train_val_per_class=30,
            test_per_class=10,
            validation_size=50,
        )
    else:
        run_experiment(
            data_dir=arguments.data_dir,
            output_dir=arguments.output_dir,
            num_iterations=arguments.iterations,
        )


if __name__ == "__main__":
    main()
