# Circuit-solving-NN

A small PyTorch network that learns to predict the node voltages of a resistor circuit, checked against the exact answer from nodal analysis, with an animation of what happens inside the network during a forward and backward pass.

![Forward and backward pass through the network](results/neural_network_animation.gif)

## The circuit

```
 Vs ──R01── (V1) ──R12── (V2) ──R02── ground
```

Inputs: the three resistances `R01, R02, R12` (10 Ω – 1 kΩ) and the source voltage `Vs` (1 – 10 V).
Outputs: the node voltages `V1, V2`.

The ground truth comes from nodal analysis (Kirchhoff's current law at each node), solved as a 2×2 linear system:

```
[ G01 + G12    −G12     ] [V1]   [ G01·Vs ]
[   −G12     G02 + G12  ] [V2] = [   0    ]        G = 1/R
```

The tests check this against the closed-form voltage-divider result.

## Why a neural network for a solvable circuit?

To be clear: the exact solver above is instant and perfect, so this is not a better way to solve circuits. It is a controlled function-approximation exercise. The answer is known exactly, so every prediction can be scored, and the mapping is non-linear in the inputs (voltages depend on *ratios* of resistances). That makes it a clean setting to study how a small MLP learns, how far it gets, and what its activations look like.

## Results

6,000 random circuits (seed 0), split 4,000 train / 1,000 validation / 1,000 test. Scored on the test set against the exact solution:

| Metric | Value |
|---|---|
| Mean absolute error, V1 | 0.132 V |
| Mean absolute error, V2 | 0.091 V |
| Median absolute error (both nodes) | 0.084 V |
| 95th-percentile absolute error | 0.294 V |
| Median relative error | 3.6 % |
| Mean relative error | 6.5 % |

![Prediction vs exact solution, and error distribution](results/test_results.png)

The mean relative error is higher than the median because of circuits where `V2` is very small: a 0.05 V miss on a 0.2 V node is 25 %. The scatter plot shows the network tracks the exact solution closely across the whole range, with a small bias at the high end.

![Training and validation loss](results/training_loss.png)

## Model

- 4 → 64 → 64 → 64 → 2 MLP with ReLU, one residual connection (layer 1 → layer 2) and dropout 0.1
- Inputs standardized with statistics from the training set only
- Adam (lr 1e-3, weight decay 1e-5), `ReduceLROnPlateau` on validation loss, 1,000 full-batch epochs, MSE loss

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements.txt
python aiCircuitSolver.py               # trains, prints metrics, writes plots to results/
python aiCircuitSolver.py --animate     # also renders the forward/backward pass GIF
python aiCircuitSolver.py --seed 3 --samples 10000 --epochs 2000
```

A full run, including the animation, takes about 20 seconds on a laptop CPU.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

The tests check the nodal solver against the closed-form divider, the physical ordering `Vs > V1 > V2 > 0`, dataset ranges and reproducibility, the network's shapes, the metric arithmetic, and that a short training run beats a predict-the-mean baseline by a wide margin. CI runs lint, tests and a short training run on every push.

## Ideas to push the error down

- Feed conductances (`1/R`) or `log R` instead of raw resistances. The physics is linear in conductance, which should make the function easier to learn.
- Predict the divider ratios `V/Vs` and multiply by `Vs` afterwards, so the network does not have to learn the scaling.
- Train with a relative-error loss so low-voltage nodes are not under-weighted.
