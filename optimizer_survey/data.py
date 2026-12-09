"""Loading Fashion-MNIST from its raw IDX files and preparing train / validation / test splits.

Fashion-MNIST ships in the same four IDX files as the original MNIST digits
(``train-images-idx3-ubyte`` ...), so this loader works for either dataset.

Array conventions (kept from the original notebook):
* features have shape ``(784, num_samples)``: one *column* per image, pixels scaled to [0, 1]
* labels have shape ``(1, num_samples)``: class ids stored as floats
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .config import (
    NUM_CLASSES,
    NUM_PIXELS,
    SPLIT_RANDOM_STATE,
    TEST_PER_CLASS,
    TRAIN_VAL_PER_CLASS,
    VALIDATION_SIZE,
)

IDX_IMAGE_HEADER_BYTES = 16
IDX_LABEL_HEADER_BYTES = 8
FULL_TRAIN_SIZE = 60_000
FULL_TEST_SIZE = 10_000

TRAIN_IMAGES_FILE = "train-images-idx3-ubyte"
TRAIN_LABELS_FILE = "train-labels-idx1-ubyte"
TEST_IMAGES_FILE = "t10k-images-idx3-ubyte"
TEST_LABELS_FILE = "t10k-labels-idx1-ubyte"


@dataclass
class DatasetSplits:
    """Train / validation / test arrays, features as ``(784, n)`` and labels as ``(1, n)``."""

    train_features: np.ndarray
    train_labels: np.ndarray
    validation_features: np.ndarray
    validation_labels: np.ndarray
    test_features: np.ndarray
    test_labels: np.ndarray


def _read_idx_images(path, num_images):
    raw_bytes = np.fromfile(path, dtype=np.uint8)
    return raw_bytes[IDX_IMAGE_HEADER_BYTES:].reshape((num_images, NUM_PIXELS)).astype(float)


def _read_idx_labels(path, num_labels):
    raw_bytes = np.fromfile(path, dtype=np.uint8)
    return raw_bytes[IDX_LABEL_HEADER_BYTES:].reshape((num_labels)).astype(float)


def load_fashion_mnist_subset(
    train_per_class,
    test_per_class,
    class_ids=tuple(range(NUM_CLASSES)),
    data_dir="data",
):
    """Load a class-balanced subset: the first ``*_per_class`` images of each requested class.

    The training subset is returned class by class (ordered); the test subset is shuffled
    with a fixed seed. Returns ``(train_features, train_labels, test_features, test_labels)``.
    """
    data_dir = Path(data_dir)
    num_train_samples = train_per_class * len(class_ids)
    num_test_samples = test_per_class * len(class_ids)

    all_train_images = _read_idx_images(data_dir / TRAIN_IMAGES_FILE, FULL_TRAIN_SIZE) / 255.0
    all_train_labels = _read_idx_labels(data_dir / TRAIN_LABELS_FILE, FULL_TRAIN_SIZE)
    all_test_images = _read_idx_images(data_dir / TEST_IMAGES_FILE, FULL_TEST_SIZE) / 255.0
    all_test_labels = _read_idx_labels(data_dir / TEST_LABELS_FILE, FULL_TEST_SIZE)

    train_images = np.zeros((num_train_samples, NUM_PIXELS))
    train_targets = np.zeros(num_train_samples)
    test_images = np.zeros((num_test_samples, NUM_PIXELS))
    test_targets = np.zeros(num_test_samples)

    for block_number, class_id in enumerate(class_ids):
        train_block = slice(block_number * train_per_class, (block_number + 1) * train_per_class)
        train_source_rows = np.where(all_train_labels == class_id)[0][:train_per_class]
        train_images[train_block, :] = all_train_images[train_source_rows, :]
        train_targets[train_block] = all_train_labels[train_source_rows]

        test_block = slice(block_number * test_per_class, (block_number + 1) * test_per_class)
        test_source_rows = np.where(all_test_labels == class_id)[0][:test_per_class]
        test_images[test_block, :] = all_test_images[test_source_rows, :]
        test_targets[test_block] = all_test_labels[test_source_rows]

    # Note: this seeds NumPy's *global* random state (kept as in the original notebook).
    np.random.seed(1)
    test_order = np.random.permutation(test_images.shape[0])
    test_images = test_images[test_order, :]
    test_targets = test_targets[test_order]

    train_features = train_images.T
    test_features = test_images.T
    train_labels = train_targets.reshape(1, -1)
    test_labels = test_targets.reshape(1, -1)
    return train_features, train_labels, test_features, test_labels


def split_train_validation(
    features, labels, validation_size=VALIDATION_SIZE, random_state=SPLIT_RANDOM_STATE
):
    """Randomly split columns of ``features`` / ``labels`` into train and validation sets."""
    train_x, validation_x, train_y, validation_y = train_test_split(
        features.T, labels.T, test_size=validation_size, random_state=random_state
    )
    return train_x.T, validation_x.T, train_y.T, validation_y.T


def prepare_datasets(
    data_dir="data",
    train_val_per_class=TRAIN_VAL_PER_CLASS,
    test_per_class=TEST_PER_CLASS,
    validation_size=VALIDATION_SIZE,
    class_ids=tuple(range(NUM_CLASSES)),
):
    """Build the train / validation / test splits used by the experiment."""
    train_val_features, train_val_labels, test_features, test_labels = load_fashion_mnist_subset(
        train_per_class=train_val_per_class,
        test_per_class=test_per_class,
        class_ids=class_ids,
        data_dir=data_dir,
    )
    train_features, validation_features, train_labels, validation_labels = split_train_validation(
        train_val_features, train_val_labels, validation_size=validation_size
    )
    return DatasetSplits(
        train_features=train_features,
        train_labels=train_labels,
        validation_features=validation_features,
        validation_labels=validation_labels,
        test_features=test_features,
        test_labels=test_labels,
    )
