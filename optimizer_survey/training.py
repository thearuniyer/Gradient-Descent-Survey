"""The training loop and accuracy evaluation."""

import numpy as np

from .network import (
    initialize_parameters,
    multi_layer_backward,
    multi_layer_forward,
    predict_classes,
    softmax_cross_entropy_gradient,
    softmax_cross_entropy_loss,
)
from .optimizers import OPTIMIZERS


def train_network(
    train_features,
    train_labels,
    validation_features,
    validation_labels,
    layer_sizes,
    num_iterations=500,
    learning_rate=0.2,
    decay_rate=0.0,
    optimizer_name="NoMomentum",
    optimizer_state=None,
    log_every=100,
):
    """Full-batch training with one of the optimizers in ``optimizers.OPTIMIZERS``.

    Each iteration: forward pass on train + validation data, loss on both, back-propagation on
    the training data only, then one optimizer step. The recorded costs are the ones computed
    *before* that step.

    ``optimizer_state`` is the dict of running statistics (see ``optimizers.py``). Pass the same
    dict to several calls to reproduce the original notebook, where one dict was shared by all
    optimizers; pass ``None`` (default) for a fresh state.

    Returns ``(train_costs, validation_costs, parameters)``.
    """
    if optimizer_name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {optimizer_name!r}; choose from {sorted(OPTIMIZERS)}")
    update_parameters = OPTIMIZERS[optimizer_name]
    if optimizer_state is None:
        optimizer_state = {}

    parameters = initialize_parameters(layer_sizes)
    train_costs = []
    validation_costs = []

    for iteration in range(num_iterations):
        # Forward pass
        train_logits, train_caches = multi_layer_forward(train_features, parameters)
        _, train_loss_cache, train_cost = softmax_cross_entropy_loss(train_logits, train_labels)

        validation_logits, _ = multi_layer_forward(validation_features, parameters)
        _, _, validation_cost = softmax_cross_entropy_loss(validation_logits, validation_labels)

        # Backward pass (training data only)
        grad_logits = softmax_cross_entropy_gradient(train_labels, train_loss_cache)
        gradients = multi_layer_backward(grad_logits, train_caches)

        # Parameter update
        parameters, learning_rate = update_parameters(
            parameters, gradients, iteration, learning_rate, optimizer_state, decay_rate
        )

        train_costs.append(train_cost)
        validation_costs.append(validation_cost)
        if log_every and iteration % log_every == 0:
            print(
                "Cost at iteration %i is: %.05f, %.05f, learning rate: %.05f"
                % (iteration, train_cost, validation_cost, learning_rate)
            )

    return train_costs, validation_costs, parameters


def accuracy_percent(features, labels, parameters):
    """Percentage of columns of ``features`` whose predicted class equals ``labels`` (1, n)."""
    predictions = predict_classes(features, parameters)
    return 100 * np.sum(predictions == labels) / labels.shape[1]
