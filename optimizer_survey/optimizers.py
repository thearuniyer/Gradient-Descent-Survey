"""The six parameter-update rules compared in this survey.

Every ``update_with_*`` function has the same shape::

    parameters, learning_rate = update_with_xxx(
        parameters, gradients, iteration, learning_rate, optimizer_state, ...)

* ``parameters`` / ``gradients`` are the flat dicts described in ``network.py``
  (``"W1"``, ``"b1"``, ... and ``"dW1"``, ``"db1"``, ...); ``parameters`` is updated in place.
* ``iteration`` is the 0-based training iteration.
* ``optimizer_state`` is a dict holding the running statistics of the optimizer (velocities,
  squared-gradient averages, ...). It is updated in place.
* the (possibly decayed) ``learning_rate`` is returned so the training loop can carry it forward.

IMPORTANT - behaviour is intentionally identical to the original notebook, including the
quirks listed in the README under "Known issues". Places where the code does not match the
textbook algorithm are marked with ``KNOWN ISSUE`` comments; they are left as-is on purpose
and are scheduled to be fixed in a later iteration.
"""

import numpy as np


def _num_layers(parameters):
    return len(parameters) // 2


def _moving_average(optimizer_state, key, new_value, decay):
    """``state[key] = decay * state[key] + (1 - decay) * new_value`` (first call: no history)."""
    if key in optimizer_state:
        optimizer_state[key] = decay * optimizer_state[key] + (1.0 - decay) * new_value
    else:
        optimizer_state[key] = (1.0 - decay) * new_value


def _running_sum(optimizer_state, key, new_value):
    """``state[key] += new_value`` (first call: no history)."""
    if key in optimizer_state:
        optimizer_state[key] = optimizer_state[key] + new_value
    else:
        optimizer_state[key] = new_value


# --- 1. Plain (full-batch) gradient descent -----------------------------------------
def update_with_gradient_descent(
    parameters, gradients, iteration, learning_rate, optimizer_state, decay_rate
):
    """theta <- theta - lr * gradient, then decay the learning rate.

    KNOWN ISSUE: the decay is applied to the *already decayed* learning rate on every
    iteration, so it compounds: lr_t = lr_{t-1} / (1 + decay_rate * t), instead of the usual
    lr_t = lr_0 / (1 + decay_rate * t).
    """
    for layer in range(1, _num_layers(parameters) + 1):
        parameters[f"W{layer}"] = parameters[f"W{layer}"] - learning_rate * gradients[f"dW{layer}"]
        parameters[f"b{layer}"] = parameters[f"b{layer}"] - learning_rate * gradients[f"db{layer}"]
    learning_rate = learning_rate * (1 / (1 + decay_rate * iteration))
    return parameters, learning_rate


# --- 2. Momentum --------------------------------------------------------------------
def update_with_momentum(
    parameters, gradients, iteration, learning_rate, optimizer_state, decay_rate, momentum=0.9
):
    """velocity <- momentum * velocity + lr * gradient;  theta <- theta - velocity.

    ``decay_rate`` is accepted only so all optimizers share one signature; it is not used.
    """
    for layer in range(1, _num_layers(parameters) + 1):
        for name, gradient_name in ((f"W{layer}", f"dW{layer}"), (f"b{layer}", f"db{layer}")):
            velocity_key = "V" + name  # "VW1", "Vb1", ...
            step = learning_rate * gradients[gradient_name]
            if velocity_key in optimizer_state:
                optimizer_state[velocity_key] = momentum * optimizer_state[velocity_key] + step
            else:
                optimizer_state[velocity_key] = step
            parameters[name] = parameters[name] - optimizer_state[velocity_key]
    return parameters, learning_rate


# --- 3. RMSProp ---------------------------------------------------------------------
def update_with_rmsprop(
    parameters, gradients, iteration, learning_rate, optimizer_state, decay_rate, epsilon=1e-7
):
    """avg_sq <- decay * avg_sq + (1 - decay) * g^2;  theta <- theta - lr * g / sqrt(avg_sq + eps).

    Here ``decay_rate`` is the moving-average coefficient (usually called rho / beta).
    """
    for layer in range(1, _num_layers(parameters) + 1):
        for name, gradient_name in ((f"W{layer}", f"dW{layer}"), (f"b{layer}", f"db{layer}")):
            avg_sq_key = "V" + name  # "VW1", "Vb1", ... (same keys as Momentum's velocity)
            _moving_average(optimizer_state, avg_sq_key, gradients[gradient_name] ** 2, decay_rate)
            parameters[name] = parameters[name] - (
                learning_rate * gradients[gradient_name]
            ) / np.sqrt(optimizer_state[avg_sq_key] + epsilon)
    return parameters, learning_rate


# --- 4. Adam ------------------------------------------------------------------------
def update_with_adam(
    parameters,
    gradients,
    iteration,
    learning_rate,
    optimizer_state,
    decay_rate,
    beta1=0.9,
    beta2=0.999,
    epsilon=1e-8,
):
    """Adam: bias-corrected first moment (mean) and second moment (uncentred variance).

    ``decay_rate`` is accepted only so all optimizers share one signature; it is not used.

    State keys: ``VFW<l>`` / ``VFb<l>`` = first moments, ``VSW<l>`` / ``VSb<l>`` = second moments.

    KNOWN ISSUE: for the *bias* second moment the update is written to the key ``SFb<l>``
    instead of ``VSb<l>``. ``VSb<l>`` therefore keeps its first-iteration value forever and the
    bias updates use a stale denominator.
    """
    for layer in range(1, _num_layers(parameters) + 1):
        weight_gradient = gradients[f"dW{layer}"]
        bias_gradient = gradients[f"db{layer}"]

        _moving_average(optimizer_state, f"VFW{layer}", weight_gradient, beta1)
        _moving_average(optimizer_state, f"VFb{layer}", bias_gradient, beta1)
        _moving_average(optimizer_state, f"VSW{layer}", weight_gradient**2, beta2)

        if f"VSb{layer}" in optimizer_state:
            # KNOWN ISSUE: result stored under the wrong key ("SFb" instead of "VSb").
            optimizer_state[f"SFb{layer}"] = (
                beta2 * optimizer_state[f"VSb{layer}"] + (1.0 - beta2) * (bias_gradient**2)
            )
        else:
            optimizer_state[f"VSb{layer}"] = (1.0 - beta2) * (bias_gradient**2)

        first_moment_correction = 1.0 - beta1 ** (iteration + 1)
        second_moment_correction = 1.0 - beta2 ** (iteration + 1)
        corrected_first_moment = {
            "W": optimizer_state[f"VFW{layer}"] / first_moment_correction,
            "b": optimizer_state[f"VFb{layer}"] / first_moment_correction,
        }
        corrected_second_moment = {
            "W": optimizer_state[f"VSW{layer}"] / second_moment_correction,
            "b": optimizer_state[f"VSb{layer}"] / second_moment_correction,
        }

        for kind in ("W", "b"):
            parameters[f"{kind}{layer}"] = parameters[f"{kind}{layer}"] - (
                learning_rate * corrected_first_moment[kind]
            ) / (np.sqrt(corrected_second_moment[kind]) + epsilon)
    return parameters, learning_rate


# --- 5. AdaGrad ---------------------------------------------------------------------
def update_with_adagrad(
    parameters, gradients, iteration, learning_rate, optimizer_state, decay_rate, epsilon=1e-7
):
    """sum_sq <- sum_sq + g^2;  theta <- theta - lr * g / (sqrt(sum_sq) + eps).

    ``decay_rate`` is accepted only so all optimizers share one signature; it is not used.
    State keys are ``"W1"``, ``"b1"``, ... (same keys as the AdaDelta function below).
    """
    for layer in range(1, _num_layers(parameters) + 1):
        for name, gradient_name in ((f"W{layer}", f"dW{layer}"), (f"b{layer}", f"db{layer}")):
            _running_sum(optimizer_state, name, gradients[gradient_name] ** 2)
            parameters[name] = parameters[name] - (
                learning_rate * gradients[gradient_name] / (np.sqrt(optimizer_state[name]) + epsilon)
            )
    return parameters, learning_rate


# --- 6. "AdaDelta" ------------------------------------------------------------------
def update_with_adadelta(
    parameters, gradients, iteration, learning_rate, optimizer_state, decay_rate, gamma=0.9, epsilon=1e-7
):
    """Moving average of squared gradients;  theta <- theta - lr * g / (sqrt(avg_sq) + eps).

    KNOWN ISSUE: this is effectively RMSProp (with ``epsilon`` outside the square root).
    True AdaDelta also keeps a moving average of squared *updates* and does not need a learning
    rate. ``decay_rate`` is not used; the coefficient is the fixed ``gamma = 0.9``.
    State keys are ``"W1"``, ``"b1"``, ... (same keys as AdaGrad).
    """
    for layer in range(1, _num_layers(parameters) + 1):
        for name, gradient_name in ((f"W{layer}", f"dW{layer}"), (f"b{layer}", f"db{layer}")):
            _moving_average(optimizer_state, name, gradients[gradient_name] ** 2, gamma)
            parameters[name] = parameters[name] - (
                learning_rate * gradients[gradient_name] / (np.sqrt(optimizer_state[name]) + epsilon)
            )
    return parameters, learning_rate


# Names used in the notebook / config  ->  update function
OPTIMIZERS = {
    "NoMomentum": update_with_gradient_descent,
    "Momentum": update_with_momentum,
    "RMSProp": update_with_rmsprop,
    "Adam": update_with_adam,
    "AdaGrad": update_with_adagrad,
    "AdaDelta": update_with_adadelta,
}
