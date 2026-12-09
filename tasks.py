"""Visualization tasks for Project 2.

Fitting stays in main.py; this module only turns fitted models into figures.
All axes are labelled with the original feature names and centimetre units.
"""

import numpy as np
from matplotlib.colors import ListedColormap

SPECIES = ("setosa", "versicolor", "virginica")
REGION_COLORS = ("#E41A1C", "#377EB8", "#4DAF4A")
REGION_CMAP = ListedColormap(REGION_COLORS)
PHASE_COLORS = ("#377EB8", "#FF7F00")


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Predicted class regions in the petal plane plus the observed flowers."""
    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        cmap=REGION_CMAP, alpha=0.32,
    )
    ax.scatter(
        X[:, 0], X[:, 1], c=y, cmap=REGION_CMAP,
        vmin=0, vmax=2, edgecolors="k", linewidths=0.5, s=30, zorder=3,
    )
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")

    cbar = ax.figure.colorbar(
        ax.collections[-1], ax=ax, ticks=[0, 1, 2], fraction=0.046, pad=0.04,
    )
    cbar.ax.set_yticklabels(SPECIES)
    cbar.set_label("Predicted / observed class")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """One probability panel per species, all on a shared 0–1 colour scale."""
    axes = np.atleast_1d(axes)
    levels = np.linspace(0.0, 1.0, 11)
    for idx, ax in enumerate(axes):
        cf = ax.contourf(
            xx, yy, probabilities[:, :, idx],
            levels=levels, cmap="viridis", vmin=0.0, vmax=1.0,
        )
        ax.set_title(f"$P$({class_names[idx]})")
        ax.set_xlabel("Petal length $x_3$ (cm)")
        if idx == 0:
            ax.set_ylabel("Petal width $x_4$ (cm)")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        cbar = ax.figure.colorbar(cf, ax=ax, ticks=[0, 0.5, 1.0], fraction=0.046, pad=0.04)
        cbar.set_label("Probability")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Observed flowers and the plane where P(virginica) = 0.5."""
    cmap = ListedColormap(PHASE_COLORS)
    ax.scatter(
        X[:, 0], X[:, 1], X[:, 2], c=y, cmap=cmap,
        vmin=1, vmax=2, edgecolors="k", linewidths=0.4, s=38, depthshade=False,
    )

    # Binary LogisticRegression stores one row: coefficients of classes_[1]
    # (virginica).  Use predict_proba to be robust to storage convention.
    virginica_idx = int(np.where(model.classes_ == 2)[0][0])
    w = model.coef_[0] if len(model.classes_) == 2 else model.coef_[virginica_idx]
    b = model.intercept_[0] if len(model.classes_) == 2 else model.intercept_[virginica_idx]
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 2)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 2)
    gx2, gx3 = np.meshgrid(x2, x3)
    # w0*x2 + w1*x3 + w2*x4 + b = 0  →  solve for x4
    gx4 = -(w[0] * gx2 + w[1] * gx3 + b) / w[2]
    ax.plot_surface(gx2, gx3, gx4, color="#999999", alpha=0.55, edgecolor="none")

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_title("Binary boundary: $P$(virginica) = 0.5")
    handles = [
        ax.scatter([], [], [], c=c, edgecolors="k", s=38, label=name, depthshade=False)
        for c, name in zip(PHASE_COLORS, ("versicolor (y=1)", "virginica (y=2)"))
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """A coloured probe grid showing P(virginica) through the 3-feature space."""
    grid_x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 9)
    grid_x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 9)
    grid_x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), 9)
    gx2, gx3, gx4 = np.meshgrid(grid_x2, grid_x3, grid_x4, indexing="ij")
    probes = np.column_stack([gx2.ravel(), gx3.ravel(), gx4.ravel()])
    p_virg = model.predict_proba(probes)[:, 1].reshape(gx2.shape)

    sc = ax.scatter(
        gx2.ravel(), gx3.ravel(), gx4.ravel(),
        c=p_virg.ravel(), cmap="plasma", vmin=0.0, vmax=1.0,
        s=26, alpha=0.7, depthshade=False,
    )
    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.62, pad=0.12)
    cbar.set_label("$P$(virginica)")

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_title("Virginica probability on a 3D probe grid")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one saved classifier state as a 2D probability region.

    ``state`` is a (W, b) pair with W of shape (2, 3): each column holds one
    class weight, so scores for standardized [length, width] probes are
    ``grid @ W + b``.  This helper is used by extension.py, not main.py.
    """
    W, b = state
    shape = tuple(shape)
    scores = grid @ W + b
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    region = probs.argmax(axis=1).reshape(shape)

    ax.contourf(
        grid[:, 0].reshape(shape), grid[:, 1].reshape(shape), region,
        levels=[-0.5, 0.5, 1.5, 2.5], cmap=REGION_CMAP, alpha=0.32,
    )
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=REGION_CMAP,
               vmin=0, vmax=2, edgecolors="k", linewidths=0.4, s=22)
    ax.set_xlabel("Petal length $x_3$ (standardized)")
    ax.set_ylabel("Petal width $x_4$ (standardized)")
    ax.set_xticks([])
    ax.set_yticks([])
