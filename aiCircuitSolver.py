import argparse
import io
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

R_MIN, R_MAX = 10.0, 1000.0
VS_MIN, VS_MAX = 1.0, 10.0
HIDDEN_DIM = 64
LAYER_SIZES = [4, HIDDEN_DIM, HIDDEN_DIM, HIDDEN_DIM, 2]
LAYER_NAMES = ["Input\n(R01, R02, R12, Vs)", "Hidden 1", "Hidden 2", "Hidden 3", "Output\n(V1, V2)"]


def solve_circuit(R, V_s):
    """Exact node voltages by nodal analysis.

    Topology: Vs --R01-- node1 --R12-- node2 --R02-- ground.
    """
    R01, R02, R12 = R
    G01, G02, G12 = 1 / R01, 1 / R02, 1 / R12
    A = np.array([[G01 + G12, -G12], [-G12, G02 + G12]])
    b = np.array([G01 * V_s, 0.0])
    return np.linalg.solve(A, b)


def generate_dataset(n_samples, rng):
    R = rng.uniform(R_MIN, R_MAX, size=(n_samples, 3))
    V_s = rng.uniform(VS_MIN, VS_MAX, size=n_samples)
    X = np.column_stack([R, V_s])
    Y = np.array([solve_circuit(r, v) for r, v in zip(R, V_s, strict=True)])
    return X, Y


class CircuitNet(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(4, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.dropout(self.relu(self.fc1(x)))
        identity = x
        x = self.dropout(self.relu(self.fc2(x)))
        x = x + identity
        x = self.relu(self.fc3(x))
        return self.fc_out(x)


@dataclass
class TrainingResult:
    model: CircuitNet
    scaler: StandardScaler
    train_losses: list = field(default_factory=list)
    val_losses: list = field(default_factory=list)


def train_model(X_train, Y_train, X_val, Y_val, epochs=1000, lr=1e-3, log_every=100):
    scaler = StandardScaler().fit(X_train)
    xt = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
    yt = torch.tensor(Y_train, dtype=torch.float32)
    xv = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
    yv = torch.tensor(Y_val, dtype=torch.float32)

    model = CircuitNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=50, factor=0.5)
    loss_fn = nn.MSELoss()
    result = TrainingResult(model=model, scaler=scaler)

    for epoch in range(epochs + 1):
        model.train()
        optimizer.zero_grad()
        train_loss = loss_fn(model(xt), yt)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(xv), yv)
        scheduler.step(val_loss)

        result.train_losses.append(train_loss.item())
        result.val_losses.append(val_loss.item())
        if log_every and epoch % log_every == 0:
            print(f"Epoch {epoch:4d}  train MSE {train_loss.item():.5f}  val MSE {val_loss.item():.5f}")
    return result


def predict(result, X):
    result.model.eval()
    with torch.no_grad():
        x = torch.tensor(result.scaler.transform(X), dtype=torch.float32)
        return result.model(x).numpy()


def error_metrics(Y_true, Y_pred):
    abs_err = np.abs(Y_pred - Y_true)
    relative = abs_err / np.abs(Y_true) * 100
    return {
        "mae_v1": float(abs_err[:, 0].mean()),
        "mae_v2": float(abs_err[:, 1].mean()),
        "mae": float(abs_err.mean()),
        "median_abs_error": float(np.median(abs_err)),
        "p95_abs_error": float(np.percentile(abs_err, 95)),
        "max_abs_error": float(abs_err.max()),
        "mean_relative_error_pct": float(relative.mean()),
        "median_relative_error_pct": float(np.median(relative)),
    }


def plot_training(result, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(result.train_losses[50:], label="Train", alpha=0.8)
    ax.plot(result.val_losses[50:], label="Validation", alpha=0.8)
    ax.set_xlabel("Epoch (from 50)")
    ax.set_ylabel("MSE (V²)")
    ax.set_title("Training and validation loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_results(Y_true, Y_pred, path):
    abs_err = np.abs(Y_pred - Y_true)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.scatter(Y_true[:, 0], Y_pred[:, 0], s=8, alpha=0.5, label="V1")
    ax.scatter(Y_true[:, 1], Y_pred[:, 1], s=8, alpha=0.5, label="V2")
    upper = max(Y_true.max(), Y_pred.max())
    ax.plot([0, upper], [0, upper], "k--", lw=1)
    ax.set_xlabel("Exact voltage (V)")
    ax.set_ylabel("Predicted voltage (V)")
    ax.set_title("Prediction vs exact solution (test set)")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.hist(abs_err.ravel(), bins=50, edgecolor="black", alpha=0.75)
    ax.axvline(abs_err.mean(), color="r", ls="--", label=f"Mean {abs_err.mean():.3f} V")
    ax.axvline(np.median(abs_err), color="g", ls="--", label=f"Median {np.median(abs_err):.3f} V")
    ax.set_xlabel("Absolute error per node (V)")
    ax.set_ylabel("Count")
    ax.set_title("Error distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def capture_activations(model, x_scaled):
    activations = {}
    handles = [
        getattr(model, name).register_forward_hook(
            lambda _m, _i, out, name=name: activations.__setitem__(name, out.detach())
        )
        for name in ("fc1", "fc2", "fc3", "fc_out")
    ]
    model.eval()
    with torch.no_grad():
        model(x_scaled)
    for handle in handles:
        handle.remove()
    return activations


def _neuron_positions():
    positions = []
    for layer_idx, size in enumerate(LAYER_SIZES):
        x = 1.0 + layer_idx * 3.0
        spacing = 8.0 / max(size, 1)
        start = 5.0 - (size - 1) * spacing / 2
        positions.append([(x, start + i * spacing) for i in range(size)])
    return positions


def _subsample(indices, k):
    if len(indices) <= k:
        return list(indices)
    step = len(indices) / k
    return [indices[int(i * step)] for i in range(k)]


def render_frame(positions, active, edges, phase, caption):
    colour = (0.85, 0.2, 0.2) if phase == "forward" else (0.5, 0.25, 0.9)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.set_xlim(-1.2, 14.2)
    ax.set_ylim(-1.6, 10.2)
    ax.set_aspect("equal")
    ax.axis("off")

    if edges:
        segments = [[positions[a][i], positions[b][j]] for a, i, b, j in edges]
        ax.add_collection(LineCollection(segments, colors=[(*colour, 0.35)], linewidths=1.0, zorder=1))

    for layer_idx, layer in enumerate(positions):
        lit = active.get(layer_idx, set())
        for neuron_idx, (x, y) in enumerate(layer):
            on = neuron_idx in lit
            ax.add_patch(
                Circle(
                    (x, y),
                    0.06 if len(layer) > 8 else 0.18,
                    facecolor=colour if on else "lightgray",
                    edgecolor="black",
                    linewidth=0.4,
                    alpha=1.0 if on else 0.5,
                    zorder=2,
                )
            )
        ax.text(layer[0][0], -0.4, LAYER_NAMES[layer_idx], ha="center", va="top", fontsize=10)

    title = "Forward pass" if phase == "forward" else "Backward pass (gradients)"
    ax.set_title(f"{title}\n{caption}", fontsize=13)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, dither=Image.Dither.NONE)


def build_animation(model, x_scaled, loss_value, path, edges_per_layer=8):
    acts = capture_activations(model, x_scaled)
    alive = [
        list(range(4)),
        [i for i in range(HIDDEN_DIM) if acts["fc1"][0, i] > 0],
        [i for i in range(HIDDEN_DIM) if acts["fc2"][0, i] > 0],
        [i for i in range(HIDDEN_DIM) if acts["fc3"][0, i] > 0],
        [0, 1],
    ]
    positions = _neuron_positions()

    def edges(a, b):
        return [
            (a, i, b, j) for i in _subsample(alive[a], edges_per_layer) for j in _subsample(alive[b], edges_per_layer)
        ]

    frames = [render_frame(positions, {0: set(alive[0])}, [], "forward", "Inputs: R01, R02, R12, Vs (standardized)")]
    for layer in range(1, 5):
        frames.append(
            render_frame(
                positions,
                {layer - 1: set(alive[layer - 1])},
                edges(layer - 1, layer),
                "forward",
                f"Signal flows into {LAYER_NAMES[layer].splitlines()[0]}",
            )
        )
        caption = (
            f"{len(alive[layer])} of {HIDDEN_DIM} neurons active after ReLU"
            if layer < 4
            else f"Predicted V1, V2. Loss {loss_value:.5f}"
        )
        frames.append(render_frame(positions, {layer: set(alive[layer])}, [], "forward", caption))
    for layer in range(4, 0, -1):
        frames.append(
            render_frame(
                positions,
                {layer: set(alive[layer])},
                edges(layer - 1, layer),
                "backward",
                f"Gradients flow back from {LAYER_NAMES[layer].splitlines()[0]}",
            )
        )
    frames.append(render_frame(positions, {0: set(alive[0])}, [], "backward", "Weights updated by Adam"))

    frames = [frames[0]] * 2 + frames + [frames[-1]] * 2
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=900, loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(
        description="Train a neural network to predict node voltages of a resistor circuit."
    )
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--animate", action="store_true", help="also render the forward/backward pass GIF")
    args = parser.parse_args()

    # A network this small is slower with many threads: they spend their time synchronising.
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    print("Generating dataset...")
    X, Y = generate_dataset(args.samples, rng)
    n_train, n_val = int(args.samples * 2 / 3), int(args.samples / 6)
    X_train, Y_train = X[:n_train], Y[:n_train]
    X_val, Y_val = X[n_train : n_train + n_val], Y[n_train : n_train + n_val]
    X_test, Y_test = X[n_train + n_val :], Y[n_train + n_val :]

    print("Training...")
    result = train_model(X_train, Y_train, X_val, Y_val, epochs=args.epochs)

    Y_pred = predict(result, X_test)
    metrics = error_metrics(Y_test, Y_pred)
    print("\n===== TEST SET (exact nodal analysis as ground truth) =====")
    for key, value in metrics.items():
        unit = "%" if key.endswith("pct") else "V"
        print(f"{key:28s} {value:.4f} {unit}")

    plot_training(result, args.out / "training_loss.png")
    plot_results(Y_test, Y_pred, args.out / "test_results.png")
    print(f"\nPlots saved to {args.out}/")

    if args.animate:
        sample = torch.tensor(result.scaler.transform(X_test[:1]), dtype=torch.float32)
        loss = float(np.mean((Y_pred[0] - Y_test[0]) ** 2))
        build_animation(result.model, sample, loss, args.out / "neural_network_animation.gif")
        print(f"Animation saved to {args.out}/neural_network_animation.gif")


if __name__ == "__main__":
    main()
