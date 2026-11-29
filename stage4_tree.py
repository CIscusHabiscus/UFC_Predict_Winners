"""
Stage 4: Decision tree (slides 9, 10 and 11)

1. Baselines (always guess Red, bet on the favorite)
2. Tune max_depth, then min_samples_leaf, using the VALIDATION set
3. Retrain on train + validation with the best settings and test ONCE
4. Classification report + confusion matrix

Run:  python3 stage4_tree.py
Needs ufc_data.py and ufc-master.csv in the same folder. Plots go to ./plots
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ufc_data import HERE, load_data, feature_lists, split_by_date, make_preprocessor

RANDOM_STATE = 42
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)

df = load_data()
numeric_all, categorical = feature_lists(df)
train, val, test = split_by_date(df)
trainval = pd.concat([train, val])                 # train + validation, used for the final model

# ---- Baselines (on the test set) ----
print("Baselines on the test set:")
print(f"  Always predict Red : {test['y'].mean():.3f}")
t = test.dropna(subset=["R_odds", "B_odds"])
print(f"  Betting favorite   : {((t['R_odds'] < t['B_odds']) == (t['y'] == 1)).mean():.3f}")


def make_tree(numeric, **params):
    return Pipeline([("prep", make_preprocessor(numeric, categorical, scale=False)),
                     ("tree", DecisionTreeClassifier(random_state=RANDOM_STATE, **params))])


def errors(numeric, **params):
    """Train on the training set; return (training error, validation error)."""
    model = make_tree(numeric, **params)
    cols = numeric + categorical
    model.fit(train[cols], train["y"])
    tr = 1 - accuracy_score(train["y"], model.predict(train[cols]))
    va = 1 - accuracy_score(val["y"], model.predict(val[cols]))
    return tr, va


def pick(values, val_errs, prefer):
    """Lowest validation error; ties go to the simpler tree."""
    lowest = min(val_errs)
    tied = [v for v, e in zip(values, val_errs) if np.isclose(e, lowest)]
    return (min(tied) if prefer == "smaller" else max(tied)), lowest


def plot_curve(values, tr, va, best, xlabel, title, filename):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(values, tr, "--o", color="#8c8c8c", ms=4, label="Training error")
    ax.plot(values, va, "-o", color="#1f5fbf", ms=5, lw=2, label="Validation error")
    ax.scatter([best], [va[list(values).index(best)]], s=170, facecolors="none",
               edgecolors="#d62728", lw=2, zorder=5, label=f"Selected: {best}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Error (1 - accuracy)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=200)
    plt.close(fig)


def run(tag, numeric):
    cols = numeric + categorical
    print("\n" + "=" * 70)
    print(f"Decision tree, feature set: {tag} ({len(cols)} features)")
    print("=" * 70)

    # ---- tune max_depth ----
    depths = list(range(1, 16))
    res = [errors(numeric, max_depth=d) for d in depths]
    for d, (tr, va) in zip(depths, res):
        print(f"  max_depth={d:2d}   train error {tr:.3f}   validation error {va:.3f}")
    best_d, _ = pick(depths, [r[1] for r in res], "smaller")
    plot_curve(depths, [r[0] for r in res], [r[1] for r in res], best_d, "max_depth",
               "Decision tree: validation error vs max_depth", f"tree_depth_{tag}.png")
    print(f"  -> selected max_depth = {best_d}")

    # ---- tune min_samples_leaf (with the best max_depth) ----
    leaves = [1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200]
    res2 = [errors(numeric, max_depth=best_d, min_samples_leaf=m) for m in leaves]
    for m, (tr, va) in zip(leaves, res2):
        print(f"  min_samples_leaf={m:3d}   train error {tr:.3f}   validation error {va:.3f}")
    best_l, lowest = pick(leaves, [r[1] for r in res2], "larger")
    plot_curve(leaves, [r[0] for r in res2], [r[1] for r in res2], best_l, "min_samples_leaf",
               f"Decision tree: validation error vs min_samples_leaf (max_depth = {best_d})",
               f"tree_leaf_{tag}.png")
    print(f"  -> selected min_samples_leaf = {best_l} (validation accuracy {1 - lowest:.3f})")

    # ---- final model: train + validation, test once ----
    final = make_tree(numeric, max_depth=best_d, min_samples_leaf=best_l)
    final.fit(trainval[cols], trainval["y"])
    p_train, p_test = final.predict(trainval[cols]), final.predict(test[cols])
    print(f"\n  FINAL ({tag}): max_depth={best_d}, min_samples_leaf={best_l}")
    print(f"  Train accuracy {accuracy_score(trainval['y'], p_train):.3f}   "
          f"macro-F1 {f1_score(trainval['y'], p_train, average='macro'):.3f}")
    print(f"  Test  accuracy {accuracy_score(test['y'], p_test):.3f}   "
          f"macro-F1 {f1_score(test['y'], p_test, average='macro'):.3f}")
    print("\n  Test classification report:")
    print(classification_report(test["y"], p_test, target_names=["Blue", "Red"], digits=3))

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(confusion_matrix(test["y"], p_test),
                           display_labels=["Blue", "Red"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Decision tree ({tag}): test")
    fig.tight_layout()
    fig.savefig(PLOTS / f"tree_confusion_{tag}.png", dpi=200)
    plt.close(fig)


run("with_odds", numeric_all)
odds_cols = ["R_odds", "B_odds", "R_ev", "B_ev"]
run("no_odds", [c for c in numeric_all if c not in odds_cols])
print("\nSaved plots to:", PLOTS)
