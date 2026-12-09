# Gradient Descent Survey: comparing six optimizers on Fashion-MNIST

A small neural network, written from scratch in NumPy (no deep-learning framework), is trained
to classify clothing images from [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).
The same network, data and starting weights are trained with **six gradient-descent optimizers**
so their behaviour can be compared side by side: plain gradient descent, Momentum, RMSProp, Adam,
AdaGrad and AdaDelta.

![Training cost by optimizer](results/cost_comparison_zoom.png)

> **Status: baseline.** This version is a readability refactor of the original notebook. The
> logic is deliberately unchanged, and a few known algorithm issues (listed under
> [Known issues](#known-issues-fixed-in-the-next-iteration)) are still present, so treat the numbers as a
> *baseline to improve on*, not as a verdict on the optimizers. See [ROADMAP.md](ROADMAP.md).

**Results website:** [`docs/`](docs/index.html) is a static, dependency-free site with interactive charts that compare how
each optimizer behaves (accuracy with error bars, cost curves, speed to reach a cost, train-vs-validation panels, a stability
heatmap and an animated toy-surface demo). To publish it, enable GitHub Pages for the `main` branch and the `/docs` folder.

## Contents

1. [The problem and the data](#the-problem-and-the-data)
2. [The model](#the-model)
3. [The optimizers](#the-optimizers)
4. [Experimental setup](#experimental-setup)
5. [Results](#results)
6. [Known issues](#known-issues-fixed-in-the-next-iteration)
7. [Project structure](#project-structure)
8. [Running it](#running-it)
9. [What's next](#whats-next)

## The problem and the data

Fashion-MNIST has 70,000 greyscale 28x28 images of Zalando products in 10 classes: T-shirt/top,
Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot. It has the same file
format and size as the original MNIST digits but is noticeably harder, mainly because several
classes look alike (Shirt / T-shirt / Pullover / Coat).

To keep full-batch training fast, a **class-balanced subset** is used (the first N images of each class):

| Split | Images | How it is built |
|-------|-------:|-----------------|
| Train | 5,000 | 600 per class from the official training set (6,000), minus the validation images |
| Validation | 1,000 | random 1,000 of those 6,000 (`random_state=42`) |
| Test | 1,000 | 100 per class from the official 10,000-image test set |

Pixels are scaled to [0, 1] and each image is flattened to a 784-vector.

![Sample images](results/sample_images.png)

## The model

A fully-connected network (multi-layer perceptron) with two hidden layers:

```
input 784  ->  Dense 500 + ReLU  ->  Dense 100 + ReLU  ->  Dense 10  ->  softmax
```

* 443,610 trainable parameters; weights start as `0.01 * N(0, 1)` with a fixed seed, so every
  optimizer starts from exactly the same point.
* Loss: softmax cross-entropy, averaged over the training samples.
* Forward and backward passes are implemented by hand in [`optimizer_survey/network.py`](optimizer_survey/network.py).
  A finite-difference gradient check on a small test network agreed with back-propagation to about 1e-9.
* Training is **full-batch**: every iteration uses all 5,000 training images, so one iteration is
  one epoch. 1,000 iterations per optimizer, learning rate 0.01.

## The optimizers

All of them update the parameters `theta` using the gradient `g` of the loss. `lr` is the learning rate.

| Optimizer | Idea | Update (simplified) |
|-----------|------|---------------------|
| **Gradient descent** ("NoMomentum") | step against the gradient | `theta -= lr * g` (with learning-rate decay) |
| **Momentum** | accumulate a velocity so consistent directions speed up and oscillations damp out | `v = 0.9*v + lr*g;  theta -= v` |
| **RMSProp** | divide by a running RMS of recent gradients so each parameter gets its own step size | `s = rho*s + (1-rho)*g^2;  theta -= lr*g / sqrt(s + eps)` |
| **Adam** | Momentum on the gradient *and* RMSProp-style scaling, with bias correction for the start of training | `m = b1*m + (1-b1)*g;  v = b2*v + (1-b2)*g^2;  theta -= lr * m_hat / (sqrt(v_hat) + eps)` |
| **AdaGrad** | per-parameter step sizes that only shrink, since the squared gradients are summed forever | `s += g^2;  theta -= lr*g / (sqrt(s) + eps)` |
| **AdaDelta** | designed as a fix for AdaGrad's ever-shrinking steps, using a moving window of squared gradients | see [Known issues](#known-issues-fixed-in-the-next-iteration): the version here is closer to RMSProp |

Hyper-parameters used: momentum 0.9, RMSProp `rho` 0.9 and `eps` 1e-7, Adam `b1` 0.9 / `b2` 0.999 / `eps` 1e-8,
AdaGrad `eps` 1e-7, AdaDelta `gamma` 0.9. Plain gradient descent decays the learning rate with factor 5e-6.

## Experimental setup

* 6 optimizers x 1,000 iterations, one run each (single seed), learning rate 0.01 for all.
* The optimizers are run in this order, which matters (see Known issues #2): RMSProp, gradient descent, Momentum, Adam, AdaGrad, AdaDelta.
* Each iteration also evaluates the validation cost (not used for training or early stopping).
* About 7 minutes per optimizer on a 2-core CPU.

## Results

Baseline run, `python run_experiment.py` (raw numbers in [`results/results.json`](results/results.json)):

| Optimizer | Train acc. | Val. acc. | Test acc. | Final train cost | Final val. cost | Lowest val. cost (iteration) |
|-----------|-----------:|----------:|----------:|-----------------:|----------------:|-----------------------------:|
| RMSProp | 96.68 % | 86.10 % | **85.40 %** | 0.066 | 0.731 | 0.404 (317) |
| AdaGrad | 97.36 % | 85.90 % | 84.80 % | 0.103 | 0.418 | **0.375 (588)** |
| AdaDelta | 96.28 % | 85.40 % | 84.20 % | 0.063 | 1.102 | 0.419 (248) |
| Momentum | 85.22 % | 83.10 % | 82.00 % | 0.434 | 0.485 | 0.485 (1000) |
| Adam | 74.94 % | 74.10 % | 72.60 % | 0.654 | 0.686 | 0.409 (184) |
| Gradient descent | 13.54 % | 11.70 % | 13.90 % | 2.286 | 2.287 | 2.287 (1000) |

![Accuracy by optimizer](results/accuracy_comparison.png)

**What the numbers show** (single run per optimizer, so read these as observations, not conclusions):

* **RMSProp, AdaGrad and AdaDelta are effectively tied.** Their test accuracies differ by 1.2 points, but with only
  1,000 test images the standard error of each is about 1.1 points. They all reach a training cost below 1.0 within 30 iterations.
* **They all overfit.** Training accuracy is 96-97 % against 84-86 % on held-out data, and validation cost climbs after its
  minimum (RMSProp: 0.40 at iteration 317 -> 0.73 at the end; AdaDelta: 0.42 -> 1.10). Early stopping or regularisation would
  help. AdaGrad's validation cost rises the least (0.375 -> 0.418), plausibly because its steps keep shrinking, though
  its train/validation accuracy gap (11.5 points) is no smaller than the other two.
* **RMSProp and AdaDelta are noisy late in training** (training cost has repeated spikes; standard deviation over the last 100
  iterations 0.14 and 0.29, versus 0.006 for AdaGrad), a typical sign that the step size is too large for an adaptive method.
* **Adam is unstable here.** Its cost shoots up to about 58 in the first few iterations and has a second excursion at
  roughly iterations 450-510 (see the full-range plot below) before settling, and it ends below the others. Adam normally does well
  at this learning rate, which is one of the reasons for suspecting the Adam bias-term bug (Known issues #1); that has not
  been verified yet.
* **Momentum works but is slow:** it stays on the initial plateau (cost about 2.30, i.e. ln 10, chance level for 10 classes) for roughly the first 100
  iterations before it starts to learn, and needs 233 iterations to get below cost 1.0, compared with about 20-35 for the adaptive methods.
* **Plain gradient descent barely moves**: cost 2.3025 -> 2.287 in 1,000 iterations, essentially chance-level accuracy. With
  this learning rate and tiny initial weights the gradients are very small, and the (compounding) learning-rate decay has already
  reduced the rate to 0.0013 by iteration 900.

![Training cost, full range](results/cost_comparison.png)

Per-optimizer training-vs-validation curves are in [`results/`](results/) (`cost_<optimizer>.png`).

## Known issues (fixed in the next iteration)

The refactor preserves the original behaviour exactly (verified by a bit-for-bit test against the original notebook code), so
these quirks are still present on purpose:

1. **Adam, bias second moment:** the updated value is stored under the key `SFb<l>` instead of `VSb<l>`, so the bias denominators never update after the first iteration.
2. **Shared optimizer state:** the original code used a mutable default argument (`velocity={}`), so one state dict is shared
   by all six runs. Momentum inherits RMSProp's squared-gradient averages (same key names) and AdaDelta inherits AdaGrad's
   accumulated squares. In this run's order, those two optimizers did not start from a clean state.
3. **Gradient descent learning-rate decay compounds:** `lr <- lr / (1 + decay * t)` is applied to the already-decayed rate every iteration.
4. **"AdaDelta" is RMSProp** with a fixed 0.9 coefficient; real AdaDelta also tracks the squared *updates* and needs no learning rate.
5. **`decay_rate` has a different meaning per optimizer** and is ignored by most of them.
6. Smaller things: `relu` derivative uses `< 0` rather than `<= 0`, `log(0)` is not guarded, the same learning rate is used for every optimizer.

Each issue is marked `KNOWN ISSUE` in the code and the fixes are planned in [ROADMAP.md](ROADMAP.md).

## Project structure

```
optimizer_survey/        the library
  config.py              all experiment settings in one place
  data.py                IDX loading, class-balanced subset, train/validation split
  network.py             init, forward/backward pass, softmax cross-entropy, prediction
  optimizers.py          the six update rules
  training.py            training loop and accuracy
  plotting.py            sample images, cost curves, accuracy chart
  experiment.py          runs all optimizers, writes results.json and plots
run_experiment.py        command-line entry point
make_plots.py            redraw the plots from results.json
download_data.py         fetch Fashion-MNIST into data/
build_site.py            turn results/results.json into docs/data/ for the website
docs/                    static results website (open docs/index.html, or serve with GitHub Pages)
notebooks/optimizer_comparison.ipynb   short walkthrough that loads and plots the results
tests/                   checks the refactor against the original notebook
legacy/Final_Code_Arun.ipynb           the original notebook, untouched
results/                 results.json and plots from the baseline run
ROADMAP.md               planned improvements
```

## Running it

```bash
pip install -r requirements.txt
python download_data.py                  # fetches Fashion-MNIST into ./data
python run_experiment.py --quick         # fast smoke test on a tiny subset
python run_experiment.py                 # full baseline, ~40 minutes on 2 cores
python -m pytest tests                   # confirm the code matches the original notebook
jupyter notebook notebooks/optimizer_comparison.ipynb
python build_site.py                     # refresh docs/data after a new run
python -m http.server -d docs            # preview the website at http://localhost:8000
```

`legacy/Final_Code_Arun.ipynb` read the data from `./data/` as well. It was written for MNIST digits, and the same file names are
used by Fashion-MNIST, so it runs unchanged on the Fashion-MNIST files.

## What's next

See [ROADMAP.md](ROADMAP.md). In short: (1) fix the algorithm issues above, (2) tune the learning rate per optimizer and repeat
with several seeds, (3) add mini-batches, Nesterov momentum and AdamW, (4) per-class analysis and a confusion matrix, (5) a static website
presenting the results.
