"""Experiment settings.

Every value here is copied from the original notebook (``legacy/Final_Code_Arun.ipynb``)
so that the refactored project reproduces the same experiment.
"""

# --- Dataset ------------------------------------------------------------------------
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIDE = 28
NUM_PIXELS = IMAGE_SIDE * IMAGE_SIDE  # 784

# A balanced subset of the full dataset is used to keep full-batch training fast.
TRAIN_VAL_PER_CLASS = 600  # 6,000 images, later split into train + validation
TEST_PER_CLASS = 100  # 1,000 images
VALIDATION_SIZE = 1000  # images carved out of the 6,000 for validation (5,000 left to train on)
SPLIT_RANDOM_STATE = 42

# --- Network ------------------------------------------------------------------------
HIDDEN_LAYER_SIZES = (500, 100)
LAYER_SIZES = [NUM_PIXELS, *HIDDEN_LAYER_SIZES, NUM_CLASSES]  # [784, 500, 100, 10]

# --- Training -----------------------------------------------------------------------
LEARNING_RATE = 0.01
NUM_ITERATIONS = 1000  # full-batch iterations (= epochs, since every step sees all samples)

# The notebook ran the optimizers in this order and reused one shared optimizer-state dict
# across runs, so the order matters for reproducing its numbers (see the README, "Known issues").
OPTIMIZER_RUN_ORDER = ["RMSProp", "NoMomentum", "Momentum", "Adam", "AdaGrad", "AdaDelta"]

# The notebook passed no `velocity` argument, so Python's mutable-default `{}` was shared by all
# six runs (e.g. AdaDelta inherited AdaGrad's accumulators). True reproduces that behaviour;
# set it to False for independent runs (planned fix, see README "Known issues").
SHARE_OPTIMIZER_STATE_ACROSS_RUNS = True

# `decay_rate` means different things per optimizer (and is ignored by most of them):
#   NoMomentum -> learning-rate decay factor, RMSProp -> moving-average coefficient,
#   Momentum / Adam / AdaGrad / AdaDelta -> ignored.
DECAY_RATES = {
    "RMSProp": 0.9,
    "NoMomentum": 0.000005,
    "Momentum": 0.0,
    "Adam": 0.9,
    "AdaGrad": 0.9,
    "AdaDelta": 0.9,
}

# Order, labels and colours used in the combined cost-comparison plot.
PLOT_ORDER = ["NoMomentum", "Momentum", "RMSProp", "Adam", "AdaDelta", "AdaGrad"]
PLOT_LABELS = {
    "NoMomentum": "No momentum",
    "Momentum": "Momentum",
    "RMSProp": "RMSProp",
    "Adam": "Adam",
    "AdaDelta": "AdaDelta",
    "AdaGrad": "AdaGrad",
}
PLOT_COLORS = {name: f"C{index + 1}" for index, name in enumerate(PLOT_ORDER)}
