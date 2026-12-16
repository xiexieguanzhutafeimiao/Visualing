"""Visualization tasks for Project 2: plotting only, fitting stays in main.py.

All axes use the original feature names and centimetre units.
"""
import numpy as np
from matplotlib.colors import ListedColormap

SPECIES = ("setosa", "versicolor", "virginica")
REGION_COLORS = ("#E41A1C", "#377EB8", "#4DAF4A")
REGION_CMAP = ListedColormap(REGION_COLORS)
PHASE_COLORS = ("#377EB8", "#FF7F00")


def _check_features(X, n):
    """Fail clearly on wrong feature count instead of plotting nonsense."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != n:
        raise ValueError(f"expected (N, {n}) features, got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("features contain NaN or infinity")
    return X


def virginica_column(model):
    """Return the predicted-probability column for virginica (class 2)."""
    classes = list(model.classes_)
    if 2 not in classes:
        raise ValueError(f"class 2 (virginica) not in classes_ {classes}")
    return classes.index(2)


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Predicted class regions in the petal plane plus the observed flowers."""
    X = _check_features(X, 2)
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=REGION_CMAP, alpha=0.32)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=REGION_CMAP, vmin=0, vmax=2,
               edgecolors="k", linewidths=0.5, s=30, zorder=3)
    ax.set(xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
           xlabel="Petal length $x_3$ (cm)", ylabel="Petal width $x_4$ (cm)")
    cbar = ax.figure.colorbar(ax.collections[-1], ax=ax,
                              ticks=[0, 1, 2], fraction=0.046, pad=0.04)
    cbar.ax.set_yticklabels(SPECIES)
    cbar.set_label("Predicted / observed class")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """One probability panel per species, all on a shared 0–1 colour scale."""
    axes = np.atleast_1d(axes)
    if probabilities.shape[-1] != len(axes):
        raise ValueError("probability columns must match the number of panels")
    levels = np.linspace(0.0, 1.0, 11)
    for idx, ax in enumerate(axes):
        cf = ax.contourf(xx, yy, probabilities[:, :, idx], levels=levels,
                         cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(f"$P$({class_names[idx]})")
        ax.set_xlabel("Petal length $x_3$ (cm)")
        if idx == 0:
            ax.set_ylabel("Petal width $x_4$ (cm)")
        ax.set(xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
        cbar = ax.figure.colorbar(cf, ax=ax, ticks=[0, 0.5, 1.0],
                                  fraction=0.046, pad=0.04)
        cbar.set_label("Probability")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Observed flowers and the clipped plane where P(virginica) = 0.5."""
    X = _check_features(X, 3)
    sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap=ListedColormap(PHASE_COLORS),
                    vmin=1, vmax=2, edgecolors="k", linewidths=0.4, s=38,
                    depthshade=False, label="Observed flowers")

    # Binary LogisticRegression stores one coefficient row (for classes_[1]).
    vi = virginica_column(model)
    w = model.coef_[0] if len(model.classes_) == 2 else model.coef_[vi]
    b = model.intercept_[0] if len(model.classes_) == 2 else model.intercept_[vi]
    if abs(w[2]) < 1e-8:
        raise ValueError("x4 coefficient is zero: cannot solve plane for x4")

    # Solve w0*x2 + w1*x3 + w2*x4 + b = 0 for x4 on a fine grid, then clip to
    # the observed x4 range so the plane cannot stretch into negative widths.
    g2, g3 = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), 24),
                         np.linspace(X[:, 1].min(), X[:, 1].max(), 24))
    g4 = -(w[0] * g2 + w[1] * g3 + b) / w[2]
    zlo, zhi = X[:, 2].min(), X[:, 2].max()
    g4 = np.ma.masked_outside(g4, zlo, zhi)
    ax.plot_surface(g2, g3, g4, color="#999999", alpha=0.55, edgecolor="none")
    ax.set(xlabel="Sepal width $x_2$ (cm)", ylabel="Petal length $x_3$ (cm)",
           zlabel="Petal width $x_4$ (cm)", zlim=(zlo, zhi),
           title="Binary boundary: $P$(virginica) = 0.5 (clipped to data range)")
    handles = [sc] + [
        ax.scatter([], [], [], c=c, edgecolors="k", s=38, label=name, depthshade=False)
        for c, name in zip(PHASE_COLORS, ("versicolor (y=1)", "virginica (y=2)"))
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Coloured probe grid plus observed flowers, P(virginica) fixed 0–1."""
    X = _check_features(X, 3)
    g2, g3, g4 = np.meshgrid(*[np.linspace(X[:, i].min(), X[:, i].max(), 9)
                                for i in range(3)], indexing="ij")
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])
    p = model.predict_proba(probes)[:, virginica_column(model)].reshape(g2.shape)
    sc = ax.scatter(g2.ravel(), g3.ravel(), g4.ravel(), c=p.ravel(),
                    cmap="plasma", vmin=0, vmax=1, s=26, alpha=0.7,
                    depthshade=False, label="Probability probes")
    obs = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y,
                     cmap=ListedColormap(PHASE_COLORS), vmin=1, vmax=2,
                     edgecolors="k", s=34, depthshade=False, label="Observed flowers")
    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.62, pad=0.12)
    cbar.set_label("$P$(virginica)")
    ax.set(xlabel="Sepal width $x_2$ (cm)", ylabel="Petal length $x_3$ (cm)",
           zlabel="Petal width $x_4$ (cm)",
           title="Virginica probability on a 3D probe grid")
    ax.legend(handles=[obs, sc], loc="upper left", fontsize=8)


# Task #4, slides 54–57 — saved-state replay hook
def draw_frame(ax, state, grid, shape, X, y):
    """One saved (W, b) state as a 2D decision region with axes and legend."""
    W, b = state
    shape = tuple(shape)
    # Saved W is (2, 3): columns are the three class weight vectors, so
    # scores = grid @ W + b gives (N, 3), one score per class.
    if W.shape != (2, 3):
        raise ValueError(f"expected W shape (2, 3) = (features, classes), got {W.shape}")
    X = _check_features(X, 2)
    scores = grid @ W + b
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    region = probs.argmax(axis=1).reshape(shape)

    ax.contourf(grid[:, 0].reshape(shape), grid[:, 1].reshape(shape), region,
                levels=[-0.5, 0.5, 1.5, 2.5], cmap=REGION_CMAP, alpha=0.32)
    sc = ax.scatter(X[:, 0], X[:, 1], c=y, cmap=REGION_CMAP, vmin=0, vmax=2,
                    edgecolors="k", linewidths=0.4, s=22)
    ax.set_xlabel("Petal length $x_3$ (standardized)")
    ax.set_ylabel("Petal width $x_4$ (standardized)")
    from matplotlib.patches import Patch
    handles = [sc] + [Patch(facecolor=c, edgecolor="k", label=n)
                      for c, n in zip(REGION_COLORS, SPECIES)]
    ax.legend(handles=handles, loc="upper left", fontsize=6)
