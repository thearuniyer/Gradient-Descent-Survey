"""A fully-connected neural network in plain NumPy: initialisation, forward / backward pass,
softmax cross-entropy loss and class prediction.

Conventions (kept from the original notebook):
* data matrices have shape ``(features, num_samples)``: one column per sample
* parameters live in a flat dict: ``"W1", "b1", "W2", "b2", ...`` (weights ``W`` and biases ``b``
  of layer 1, 2, ...); gradients use the same names with a ``d`` prefix (``"dW1"``, ``"db1"``, ...)
* hidden layers use ReLU; the last layer is linear and produces the *logits*
"""

import numpy as np


# --- Initialisation -----------------------------------------------------------------
def initialize_parameters(layer_sizes):
    """Small random weights and biases: ``0.01 * N(0, 1)``.

    Seeds NumPy's global random state with 0, so every optimizer starts from identical weights.
    """
    np.random.seed(0)
    parameters = {}
    for layer in range(1, len(layer_sizes)):
        parameters[f"W{layer}"] = np.random.randn(layer_sizes[layer], layer_sizes[layer - 1]) * 0.01
        parameters[f"b{layer}"] = np.random.randn(layer_sizes[layer], 1) * 0.01
    return parameters


# --- Activation functions -----------------------------------------------------------
def relu_forward(pre_activation):
    activation = np.maximum(0, pre_activation)
    cache = {"pre_activation": pre_activation}
    return activation, cache


def relu_backward(grad_activation, cache):
    grad_pre_activation = np.array(grad_activation, copy=True)
    grad_pre_activation[cache["pre_activation"] < 0] = 0
    return grad_pre_activation


def linear_activation_forward(pre_activation):
    return pre_activation, {}


def linear_activation_backward(grad_activation, cache):
    return np.array(grad_activation, copy=True)


ACTIVATION_FORWARD = {"relu": relu_forward, "linear": linear_activation_forward}
ACTIVATION_BACKWARD = {"relu": relu_backward, "linear": linear_activation_backward}


# --- Forward pass -------------------------------------------------------------------
def linear_forward(prev_activation, weights, biases):
    pre_activation = np.dot(weights, prev_activation) + biases
    cache = {"prev_activation": prev_activation, "weights": weights, "biases": biases}
    return pre_activation, cache


def layer_forward(prev_activation, weights, biases, activation_name):
    pre_activation, linear_cache = linear_forward(prev_activation, weights, biases)
    activation, activation_cache = ACTIVATION_FORWARD[activation_name](pre_activation)
    cache = {"linear_cache": linear_cache, "activation_cache": activation_cache}
    return activation, cache


def multi_layer_forward(features, parameters):
    """Run the whole network. Returns the output-layer logits and one cache per layer."""
    num_layers = len(parameters) // 2
    activation = features
    caches = []
    for layer in range(1, num_layers):  # hidden layers: ReLU
        activation, cache = layer_forward(
            activation, parameters[f"W{layer}"], parameters[f"b{layer}"], "relu"
        )
        caches.append(cache)

    logits, cache = layer_forward(
        activation, parameters[f"W{num_layers}"], parameters[f"b{num_layers}"], "linear"
    )
    caches.append(cache)
    return logits, caches


# --- Backward pass ------------------------------------------------------------------
def linear_backward(grad_pre_activation, linear_cache):
    prev_activation = linear_cache["prev_activation"]
    weights = linear_cache["weights"]
    num_samples = prev_activation.shape[1]

    grad_weights = (1 / num_samples) * np.dot(grad_pre_activation, prev_activation.T)
    grad_biases = (1 / num_samples) * np.sum(grad_pre_activation, axis=1, keepdims=True)
    grad_prev_activation = np.dot(weights.T, grad_pre_activation)
    return grad_prev_activation, grad_weights, grad_biases


def layer_backward(grad_activation, cache, activation_name):
    grad_pre_activation = ACTIVATION_BACKWARD[activation_name](grad_activation, cache["activation_cache"])
    return linear_backward(grad_pre_activation, cache["linear_cache"])


def multi_layer_backward(grad_logits, caches):
    """Back-propagate ``grad_logits`` (loss gradient w.r.t. the logits) through every layer."""
    num_layers = len(caches)
    gradients = {}
    grad_activation = grad_logits
    activation_name = "linear"  # the output layer is linear, every layer below it is ReLU
    for layer in reversed(range(1, num_layers + 1)):
        grad_activation, gradients[f"dW{layer}"], gradients[f"db{layer}"] = layer_backward(
            grad_activation, caches[layer - 1], activation_name
        )
        activation_name = "relu"
    return gradients


# --- Loss ---------------------------------------------------------------------------
def softmax(logits):
    """Column-wise softmax (shifted by the column maximum for numerical stability)."""
    exponentials = np.exp(logits - np.amax(logits, axis=0))
    return exponentials / np.sum(exponentials, axis=0)


def softmax_cross_entropy_loss(logits, labels):
    """Mean cross-entropy between softmax(logits) and integer ``labels`` of shape (1, n).

    Returns ``(probabilities, cache, loss)``.
    """
    num_samples = labels.shape[1]
    probabilities = softmax(logits)
    cache = {"logits": logits}
    loss = np.sum(-np.log(np.choose(labels.astype(np.int64), probabilities))) / num_samples
    return probabilities, cache, loss


def softmax_cross_entropy_gradient(labels, cache):
    """Gradient of the *summed* cross-entropy w.r.t. the logits: ``softmax(logits) - one_hot``.

    The ``1 / num_samples`` averaging is applied later, inside ``linear_backward``.
    """
    logits = cache["logits"]
    one_hot_labels = np.eye(logits.shape[0])[labels.astype(np.int64).reshape(-1)].T
    return softmax(logits) - one_hot_labels


# --- Prediction ---------------------------------------------------------------------
def predict_classes(features, parameters):
    """Most likely class id for every column of ``features``."""
    logits, _ = multi_layer_forward(features, parameters)
    return np.argmax(softmax(logits), axis=0)
