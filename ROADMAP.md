# Roadmap: making this a stronger project

Iteration 1 (done): readable refactor, behaviour unchanged, verified bit-for-bit against the
original notebook (`tests/test_equivalence_with_legacy.py`).

The items below are ordered by value. Nothing here has been applied yet.

## Iteration 2 - fix the algorithms (the "logic" pass)

| # | Issue | Where | Fix |
|---|-------|-------|-----|
| 1 | Adam bias second-moment written to `SFb` instead of `VSb` | `update_with_adam` | write to `VSb`; add a test that the state keys are `VFW/VFb/VSW/VSb` only |
| 2 | Optimizer state shared between runs (mutable default `{}`) | `config.SHARE_OPTIMIZER_STATE_ACROSS_RUNS` | set to `False`; each run starts from a fresh state |
| 3 | Learning-rate decay compounds | `update_with_gradient_descent` | `lr_t = lr_0 / (1 + decay * t)`, keep `lr_0` separate |
| 4 | "AdaDelta" is RMSProp | `update_with_adadelta` | implement real AdaDelta (running average of squared updates, no learning rate) |
| 5 | `decay_rate` means a different thing per optimizer | `config.DECAY_RATES` | give each optimizer its own named hyperparameters (`rho`, `beta1`, `beta2`, `lr_decay`, ...) |
| 6 | `relu_backward` uses `< 0` | `network.py` | `<= 0` (the usual convention) |
| 7 | `log(0)` possible in the loss; `np.choose` limited to 32 classes | `softmax_cross_entropy_loss` | clip probabilities / use fancy indexing |
| 8 | Weight init `0.01 * N(0,1)` for every layer size | `initialize_parameters` | He init `sqrt(2 / fan_in)`; compare both |

Because the equivalence test pins today's behaviour, each fix should land as its own small change
that updates the corresponding expectation, so the effect on the results is attributable.

## Iteration 3 - make the comparison scientifically fair

* **Tune per optimizer.** One learning rate (0.01) for all six favours Adam/RMSProp and
  handicaps plain GD and Momentum. Sweep e.g. `[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]` for
  each optimizer and compare each at its best validation result.
* **Repeat with several seeds** (3-5) and report mean +/- std; one run cannot separate optimizer
  differences from initialisation noise.
* **Mini-batch training.** Currently every iteration uses all 5,000 images, so "iteration" =
  "epoch". Add mini-batches (e.g. 64/128) and plot against epochs and wall-clock time.
* **Add the missing classics:** Nesterov momentum (a commented-out stub exists in the notebook),
  AdamW, and SGD with a learning-rate schedule.
* **Use all the data.** 5,000 training images is a small subset; run the best configuration on
  the full 60,000 images and report the 10,000-image test set once, at the end.
* **Select by validation, report on test.** Pick the best epoch / hyper-parameters on the
  validation set only.

## Iteration 4 - deeper analysis for the write-up

* Per-class accuracy, confusion matrix, and the most-confused pairs (shirt / T-shirt / pullover / coat).
* Gradient and weight-update norms per layer over time; dead-ReLU fraction.
* Loss landscape slice or 2-D trajectory plot on a toy function (Rosenbrock) to *show* what each
  optimizer does - a good visual for the website.
* Speed vs accuracy: seconds per iteration, iterations to reach a target loss.
* Compare against a NumPy-free baseline (scikit-learn `MLPClassifier`, or PyTorch with the same
  architecture) to validate the from-scratch implementation.

## Engineering

* Replace the string-keyed dicts (`"VW1"`, `"dW2"`, ...) with a small `Layer` / `Optimizer` class
  hierarchy, so a new optimizer is one class instead of 30 lines of dict bookkeeping.
* Seed a local `np.random.default_rng(seed)` instead of the global `np.random.seed(...)`.
* Add type hints, docstring examples, GitHub Actions (run `pytest` on every push), `pyproject.toml`.
* Vectorise / speed up: `float32`, avoid the unused first-layer `dA_prev` product, run the validation
  forward pass every k iterations.

## Iteration 5 - static website (planned for later)

Everything needed is already in `results/results.json` plus the PNGs, so the site can be plain
HTML + JS (e.g. Chart.js or Plotly) hosted on GitHub Pages:

1. Intro: the dataset and the question ("which optimizer trains fastest / best?").
2. Interactive cost curves: toggle optimizers, log/linear axis, train/validation.
3. Accuracy table and bar chart.
4. An "optimizers explained" section with the update equations (KaTeX).
5. Link to the repo and the notebook.
