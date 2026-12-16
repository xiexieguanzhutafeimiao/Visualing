# Project 2 · Classifier visualization

Use Matplotlib to show what fitted classifiers predict on the Iris dataset. The supplied `main.py` prepares the data, fits the models and calls the plotting functions. Complete the four required functions in `tasks.py`, then add an explained extension of your choice.

The four task links below open the original pages from the lecture. Iris is included with scikit-learn.

| Section | Lecture pages                                  |
| --- |------------------------------------------------|
| Task #1 · Compare classifiers | 15–21                                          |
| Task #2 · Draw a 3D boundary | 22–24                                          |
| Task #3 · Draw 3D probabilities | 25; page 26 shows an optional overlay          |
| Task #4 · Explain an extension | 27–29; page 26 gives another extension example |
| Checks and submission | 30                                             |

## Run the starter

Open a terminal in `project2-visualization-student`, then run:

```bash
python -m pip install -r requirements.txt
python main.py
```

The starter loads Iris through scikit-learn and runs the supplied model pipeline. It reports six unfinished plotting calls and produces no completed assignment figures yet. Task #1 calls each of its two plotting functions for two classifiers, so four required functions produce six calls.

After implementing the required functions, run:

```bash
python main.py --completed
```

This flag fails if a required plotting call still raises `NotImplementedError`. Inspect the generated figures yourself. Check the axes, colors and explanations against the figures after running it.

## Task #1

Compare **at least two classifiers** for three species using two features. The starter supplies logistic regression and random forest. Keep the same training/validation split, feature coordinates and plotting limits when comparing them.

The inputs are petal length `x₃` and petal width `x₄`, in centimeters. `X[:, 0]` contains petal length and `X[:, 1]` contains petal width. The supplied stratified split uses 105 training rows and 45 validation rows. The scaler is fitted to the training rows and reused for validation and probe coordinates.

Complete these functions in `tasks.py`.

- `plot_regions(ax, xx, yy, region, X, y)` draws the predicted class regions and the observed flowers.
- `plot_probabilities(axes, xx, yy, probabilities, class_names)` draws one probability panel per species, with a common 0–1 scale and meaningful colorbars.

With the supplied pair of classifiers, the outputs are `outputs/logistic_regions.png`, `outputs/logistic_probabilities.png`, `outputs/forest_regions.png` and `outputs/forest_probabilities.png`. Compare both the visible prediction patterns and the validation results. Match probability columns to species using the model's class order.

[Lecture · slides 15–21](task-sources/Task-1.pdf) · [Open tasks.py](tasks.py)

## Task #2

Draw a 3D view of the binary classifier's decision boundary. Complete `plot_boundary_3d(ax, model, X, y)` with the observed flowers and the plane where `P(virginica) = 0.5`.

The feature order is sepal width `x₂`, petal length `x₃`, then petal width `x₄`, all in centimeters. The supplied binary model uses versicolor and virginica and is fitted to all 100 non-setosa flowers in raw units. Explain its geometry with these same three feature axes. Describe these outputs as views of the fitted model’s geometry.

The output is `outputs/boundary_3d.png`.

[Lecture · slides 22–24](task-sources/Task-2.pdf) · [Open tasks.py](tasks.py)

## Task #3

Show how the same binary classifier's probability changes throughout the three-feature space. Complete `plot_probability_3d(ax, model, X, y)`.

A colored 3D probe grid is one valid approach. Color each probe by a named species probability, label all three feature axes and use a fixed 0–1 probability scale. Probability slices may accompany the required 3D view. The binary model's `classes_` is `[1, 2]`, corresponding to versicolor and virginica, so read its probability columns in that order.

The output is `outputs/probability_3d.png`. Page 26 demonstrates an optional overlay combining the decision plane and probability probes.

[Lecture · slide 25](task-sources/Task-3.pdf) · [Open tasks.py](tasks.py) · [Read the supplied model and data pipeline](main.py)

## Task #4

Add an explained extension that helps the reader answer a question about the classifier. Examples include combining the 3D boundary and probability view, or replaying saved classifier states as an animation.

`draw_frame(ax, state, grid, shape, X, y)` is an optional hook for a saved-state extension. Choose the functions and output filenames appropriate to your own extension. Include its output and explain what you implemented and what it makes visible.

Include your extension output alongside the six core figures and identify your contribution in the report.

For a saved-state replay, use the [saved weights and biases](data/learning_states.npz) and [accuracy history](data/learning_history.csv). Each of the 301 rows in the history records one epoch. At epoch `e`, `weights[e]` has shape `(2, 3)` and `biases[e]` has shape `(3,)`. The states take standardized petal measurements in the order `[petal length, petal width]`. Use the scaler fitted on the supplied training split.

[Lecture · slides 27–29](task-sources/Task-4.pdf) · [Open tasks.py](tasks.py)

## Report and submission

Submit your implementation (upload a whole project to GitHub), the figures for Tasks #1–3 (shown in report), the output for Task #4 and a report connecting your explanations to those figures.

A strong report (<=8 pages) explains the axes, units and colors, states the evaluation setup, compares the classifiers, discusses an overlap or error, explains the 3D views and identifies the student's contribution. A synthetic probe is a chosen model input. The 3D model uses all 100 binary samples for fitting, while the 2D comparison evaluates the held-out 45 flowers.

Assessment remains **code 30 + report 70**.

---

## Implementation notes (student additions)

This section documents the completed implementation; everything above is the original assignment brief.

### Project structure

```
project2-visualization-student/
├── main.py                      supplied data/model pipeline; calls the four plotting functions
├── tasks.py                     COMPLETED: plot_regions, plot_probabilities,
│                                plot_boundary_3d, plot_probability_3d, draw_frame
├── extension.py                 Task #4 extension: saved-state replay (added by student)
├── requirements.txt             numpy, matplotlib, scikit-learn, Pillow
├── data/
│   ├── learning_states.npz      301 saved (W, b) states, W=(2,3), b=(3,)
│   └── learning_history.csv     301 epochs of train/val accuracy
├── outputs/                     seven generated PNG figures
├── task-sources/                lecture PDFs for Tasks #1–#4
└── report/                      SZU LaTeX report (main.tex + figs/)
```

### What was implemented

- `tasks.py` holds the four required plotting functions plus the optional `draw_frame` hook. Every function validates inputs with `ValueError` (wrong feature count, non-finite values, a zero `x4` coefficient) instead of plotting misleading figures.
- `plot_boundary_3d` solves the plane for `x4` on a 24×24 grid, clips it to the observed `x4` range (1.0–2.5 cm) and fixes `zlim`, so the Z axis is no longer stretched into negative petal widths.
- `plot_probability_3d` reads the virginica column via `model.classes_` (no hard-coded index), overlays the observed flowers and adds a legend.
- `draw_frame` keeps axes ticks and a species legend, and accepts the saved `W` of shape `(2, 3)` as `scores = grid @ W + b`.

### Task #4 extension

`extension.py` replays four saved classifier states (epochs 0, 5, 30, 300) as decision-region snapshots on one probe grid, with the accuracy history below. It answers: *how does the decision geometry form during training, and when does it converge?* Validation accuracy peaks near 95.56% at epoch 125 and settles at 91.11% by epoch 300 — the figure makes that mild overfitting visible. Output: `outputs/learning_replay.png`.

### How to run

```bash
python -m pip install -r requirements.txt
python main.py --completed     # six core figures in outputs/
python extension.py            # learning_replay.png
python main.py --interactive   # text/image retrieval-style interaction
```

Tested on Windows 11, Python 3.13.14, NumPy 2.4.6, Matplotlib 3.10.9, scikit-learn 1.9.1, Pillow 12.2.0.
