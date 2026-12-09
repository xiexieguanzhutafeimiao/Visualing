"""Task #4 extension: replay saved classifier states as decision-region frames.

The saved (W, b) pairs come from data/learning_states.npz and take standardized
[petal length, petal width] inputs.  This script draws four training snapshots
on the same probe grid and adds the accuracy history, so the reader can see how
the three linear score surfaces turn into class regions over epochs.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tasks import draw_frame

ROOT = Path(__file__).resolve().parent
EPOCHS = (0, 5, 30, 300)


def main():
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    states = np.load(ROOT / "data" / "learning_states.npz")
    weights, biases = states["weights"], states["biases"]

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, _ = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42,
    )
    scaler = StandardScaler().fit(X[train])
    Xs = scaler.transform(X)

    with (ROOT / "data" / "learning_history.csv").open(newline="") as fh:
        history = list(csv.DictReader(fh))
    epochs = [int(float(r["epoch"])) for r in history]
    train_acc = [float(r["train_accuracy"]) for r in history]
    val_acc = [float(r["val_accuracy"]) for r in history]

    gx = np.linspace(-2.2, 2.6, 120)
    gy = np.linspace(-1.7, 1.9, 120)
    xx, yy = np.meshgrid(gx, gy)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    shape = xx.shape

    fig = plt.figure(figsize=(13, 7), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[3, 1])
    for col, epoch in enumerate(EPOCHS):
        ax = fig.add_subplot(gs[0, col])
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, shape, Xs, y)
        ax.set_title(
            f"Epoch {epoch} · train {train_acc[epoch]:.1%}\nval {val_acc[epoch]:.1%}",
            fontsize=10,
        )

    ax_acc = fig.add_subplot(gs[1, :])
    ax_acc.plot(epochs, train_acc, label="Training accuracy", color="#377EB8", lw=1.5)
    ax_acc.plot(epochs, val_acc, label="Validation accuracy", color="#FF7F00", lw=1.5)
    for epoch in EPOCHS:
        ax_acc.axvline(epoch, color="#999999", ls=":", lw=1)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.2, 1.02)
    ax_acc.legend(loc="lower right", fontsize=9)
    ax_acc.grid(alpha=0.25)

    fig.suptitle(
        "Saved-state replay: decision regions and accuracy across training",
        fontsize=13,
    )
    target = out / "learning_replay.png"
    fig.savefig(target, dpi=160)
    plt.close(fig)
    print("SAVED", target.name)


if __name__ == "__main__":
    main()
