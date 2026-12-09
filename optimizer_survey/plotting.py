"""Plots: sample images, per-optimizer cost curves and the combined optimizer comparison."""

from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
import numpy as np

from .config import CLASS_NAMES, IMAGE_SIDE, PLOT_COLORS, PLOT_LABELS, PLOT_ORDER


def _finish(figure, save_path, show):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)


def plot_sample_images(features, labels, images_per_class=5, save_path=None, show=False):
    """Grid with ``images_per_class`` example images for every class present in ``labels``."""
    label_row = labels.reshape(-1).astype(int)
    class_ids = sorted(set(label_row.tolist()))
    figure, axes = plt.subplots(
        len(class_ids), images_per_class, figsize=(images_per_class * 1.2, len(class_ids) * 1.2)
    )
    axes = np.atleast_2d(axes)
    for row, class_id in enumerate(class_ids):
        columns = np.where(label_row == class_id)[0][:images_per_class]
        for col in range(images_per_class):
            axis = axes[row, col]
            axis.axis("off")
            if col < len(columns):
                axis.imshow(features[:, columns[col]].reshape(IMAGE_SIDE, IMAGE_SIDE), cmap="gray")
            if col == 0:
                axis.set_title(CLASS_NAMES[class_id], fontsize=8, loc="left")
    figure.tight_layout()
    _finish(figure, save_path, show)


def plot_train_vs_validation_cost(
    train_costs, validation_costs, optimizer_name, save_path=None, show=False
):
    """Training vs validation cross-entropy for one optimizer."""
    figure, axis = plt.subplots()
    iterations = range(1, len(train_costs) + 1)
    axis.plot(iterations, train_costs, color="g", label="training cost")
    axis.plot(iterations, validation_costs, color="orange", label="validation cost")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Cost: multiclass cross-entropy")
    axis.set_title(f"Training vs validation cost - {PLOT_LABELS.get(optimizer_name, optimizer_name)}")
    axis.legend()
    _finish(figure, save_path, show)


def plot_optimizer_comparison(train_costs_by_optimizer, y_limits=None, save_path=None, show=False):
    """Training cost of every optimizer in one chart. ``y_limits=(bottom, top)`` zooms in."""
    figure, axis = plt.subplots()
    for optimizer_name in PLOT_ORDER:
        if optimizer_name not in train_costs_by_optimizer:
            continue
        costs = train_costs_by_optimizer[optimizer_name]
        axis.plot(
            range(1, len(costs) + 1),
            costs,
            color=PLOT_COLORS[optimizer_name],
            label=PLOT_LABELS[optimizer_name],
        )
    if y_limits is not None:
        axis.set_ylim(*y_limits)
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Cost: multiclass cross-entropy")
    axis.set_title("Training cost by optimizer")
    axis.legend()
    _finish(figure, save_path, show)


def plot_accuracy_comparison(accuracy_by_optimizer, save_path=None, show=False):
    """Grouped bars: train / validation / test accuracy per optimizer."""
    names = [name for name in PLOT_ORDER if name in accuracy_by_optimizer]
    positions = np.arange(len(names))
    bar_width = 0.27
    figure, axis = plt.subplots(figsize=(8, 4))
    for offset, split in zip((-bar_width, 0, bar_width), ("train", "validation", "test")):
        axis.bar(
            positions + offset,
            [accuracy_by_optimizer[name][split] for name in names],
            bar_width,
            label=split,
        )
    axis.set_xticks(positions)
    axis.set_xticklabels([PLOT_LABELS[name] for name in names])
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("Accuracy by optimizer")
    axis.legend()
    _finish(figure, save_path, show)
