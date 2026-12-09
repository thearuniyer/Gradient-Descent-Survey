"""The refactor must not change behaviour: compare against the ORIGINAL notebook code.

The legacy function-definition cells of ``legacy/Final_Code_Arun.ipynb`` are executed as-is and
their outputs compared, bit for bit, with the new ``optimizer_survey`` package.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from optimizer_survey.config import DECAY_RATES, OPTIMIZER_RUN_ORDER
from optimizer_survey.data import load_fashion_mnist_subset, prepare_datasets
from optimizer_survey.network import (
    initialize_parameters,
    multi_layer_backward,
    multi_layer_forward,
    predict_classes,
    softmax_cross_entropy_gradient,
    softmax_cross_entropy_loss,
)
from optimizer_survey.training import train_network

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_NOTEBOOK = PROJECT_ROOT / "legacy" / "Final_Code_Arun.ipynb"
LEGACY_DEFINITION_CELLS = (0, 1, 3, 4, 5, 6, 7, 9, 10)  # imports + function definitions only

SMALL_LAYER_SIZES = [784, 40, 16, 10]
SMALL_TRAIN_PER_CLASS = 30
SMALL_TEST_PER_CLASS = 10
SMALL_VALIDATION_SIZE = 50
ITERATIONS = 25
LEARNING_RATE = 0.01


@pytest.fixture()
def legacy(monkeypatch):
    """A fresh namespace holding the original notebook's functions (fresh mutable defaults)."""
    monkeypatch.chdir(PROJECT_ROOT)  # the legacy loader reads ./data relative to the cwd
    notebook = json.loads(LEGACY_NOTEBOOK.read_text())
    namespace = {}
    for cell_number in LEGACY_DEFINITION_CELLS:
        exec("".join(notebook["cells"][cell_number]["source"]), namespace)
    return namespace


@pytest.fixture()
def small_datasets():
    return prepare_datasets(
        data_dir=PROJECT_ROOT / "data",
        train_val_per_class=SMALL_TRAIN_PER_CLASS,
        test_per_class=SMALL_TEST_PER_CLASS,
        validation_size=SMALL_VALIDATION_SIZE,
    )


def test_loader_matches_legacy(legacy):
    new = load_fashion_mnist_subset(30, 10, data_dir=PROJECT_ROOT / "data")
    old = legacy["mnist"](
        noTrSamples=300, noTsSamples=100, noTrPerClass=30, noTsPerClass=10
    )
    for new_array, old_array in zip(new, old):
        assert np.array_equal(new_array, old_array)


def test_loader_matches_legacy_for_class_subset(legacy):
    new = load_fashion_mnist_subset(10, 5, class_ids=(0, 5, 8), data_dir=PROJECT_ROOT / "data")
    old = legacy["mnist"](
        noTrSamples=30, noTsSamples=15, digit_range=[0, 5, 8], noTrPerClass=10, noTsPerClass=5
    )
    for new_array, old_array in zip(new, old):
        assert np.array_equal(new_array, old_array)


def test_initialisation_matches_legacy(legacy):
    new = initialize_parameters(SMALL_LAYER_SIZES)
    old = legacy["initialize_multilayer_weights"](SMALL_LAYER_SIZES)
    assert new.keys() == old.keys()
    for key in new:
        assert np.array_equal(new[key], old[key])


def test_forward_loss_backward_predict_match_legacy(legacy, small_datasets):
    features = small_datasets.train_features
    labels = small_datasets.train_labels
    parameters = initialize_parameters(SMALL_LAYER_SIZES)

    new_logits, new_caches = multi_layer_forward(features, parameters)
    old_logits, old_caches = legacy["multi_layer_forward"](features, parameters)
    assert np.array_equal(new_logits, old_logits)

    _, new_cache, new_loss = softmax_cross_entropy_loss(new_logits, labels)
    _, old_cache, old_loss = legacy["softmax_cross_entropy_loss"](old_logits, labels)
    assert new_loss == old_loss

    new_gradient = softmax_cross_entropy_gradient(labels, new_cache)
    old_gradient = legacy["softmax_cross_entropy_loss_der"](labels, old_cache)
    assert np.array_equal(new_gradient, old_gradient)

    new_gradients = multi_layer_backward(new_gradient, new_caches)
    old_gradients = legacy["multi_layer_backward"](old_gradient, old_caches, parameters)
    assert new_gradients.keys() == old_gradients.keys()
    for key in new_gradients:
        assert np.array_equal(new_gradients[key], old_gradients[key])

    assert np.array_equal(
        predict_classes(small_datasets.test_features, parameters),
        legacy["classify"](small_datasets.test_features, parameters),
    )


def test_all_six_optimizers_match_legacy_in_notebook_order(legacy, small_datasets):
    """Runs RMSProp, NoMomentum, Momentum, Adam, AdaGrad, AdaDelta in the notebook's order.

    The legacy code shares one mutable-default ``velocity`` dict between runs; the new code
    reproduces that by passing one shared ``optimizer_state`` dict. Costs and final weights
    must be identical for every optimizer.
    """
    shared_state = {}
    for optimizer_name in OPTIMIZER_RUN_ORDER:
        decay_rate = DECAY_RATES[optimizer_name]
        new_train, new_validation, new_parameters = train_network(
            small_datasets.train_features,
            small_datasets.train_labels,
            small_datasets.validation_features,
            small_datasets.validation_labels,
            SMALL_LAYER_SIZES,
            num_iterations=ITERATIONS,
            learning_rate=LEARNING_RATE,
            decay_rate=decay_rate,
            optimizer_name=optimizer_name,
            optimizer_state=shared_state,
            log_every=0,
        )

        legacy_kwargs = dict(
            num_iterations=ITERATIONS,
            learning_rate=LEARNING_RATE,
            updation_param=optimizer_name,
        )
        # The notebook only passed decay_rate for some optimizers (Momentum used the default 0.0).
        if optimizer_name != "Momentum":
            legacy_kwargs["decay_rate"] = decay_rate
        old_train, old_validation, old_parameters = legacy["multi_layer_network"](
            small_datasets.train_features,
            small_datasets.train_labels,
            small_datasets.validation_features,
            small_datasets.validation_labels,
            SMALL_LAYER_SIZES,
            **legacy_kwargs,
        )

        assert new_train == old_train, optimizer_name
        assert new_validation == old_validation, optimizer_name
        assert new_parameters.keys() == old_parameters.keys()
        for key in new_parameters:
            assert np.array_equal(new_parameters[key], old_parameters[key]), (optimizer_name, key)

    # The shared state (including the stray "SFb" Adam keys) must match too.
    legacy_state = legacy["multi_layer_network"].__defaults__[-1]
    assert shared_state.keys() == legacy_state.keys()
    for key in shared_state:
        assert np.array_equal(shared_state[key], legacy_state[key]), key
