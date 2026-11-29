"""
Stage 5: Logistic regression (slides 12, 13 and 14)

1. Tune C (regularization strength) for L2 regularization on the VALIDATION set   -> slide 12
2. Compare L1 vs L2 regularization across C on the validation set                   -> slide 13
3. Retrain on train + validation with the best settings and test ONCE               -> slide 14
4. Classification report, confusion matrix, and the biggest coefficients

Run:  python3 stage5_logreg.py
Needs ufc_data.py and ufc-master.csv in the same folder. Plots go to ./plots
"""

import warnings
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.pipeline import Pipeline

from ufc_data import HERE, load_data, feature_lists, split_by_date, make_preprocessor

RANDOM_STATE = 42
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)

df = load_data()
numeric_all, categorical = feature_lists(df)
train, val, test = split_by_date(df)
trainval = pd.concat([train, val])

C_VALUES = list(np.logspace(-5, 2, 15))      # 0.00001 ... 100 (half-decade steps)


SKLEARN_VERSION = tuple(int(x) for x in sklearn.__version__.split(".")[:2])


def penalty_args(penalty):
    """Newer scikit-learn (1.8+) replaced 'penalty' with 'l1_ratio' (0 = L2, 1 = L1)."""
    if SKLEARN_VERSION >= (1, 8):
        return {"l1_ratio": 1.0 if penalty == "l1" else 0.0}
    return {"penalty": penalty}


def make_lr(numeric, penalty, C):
    # liblinear supports both L1 and L2 penalties and works well on small data
    return Pipeline([
        ("prep", make_preprocessor(numeric, categorical, scale=True)),   # logistic regression needs scaling
        ("lr", LogisticRegression(C=C, solver="liblinear", max_iter=5000,
                                  random_state=RANDOM_STATE, **penalty_args(penalty))),
    ])


def errors(numeric, penalty, C):
    """Train on the training set; return (training error, validation error)."""
    cols = numeric + categorical
    model = make_lr(numeric, penalty, C)
    model.fit(train[cols], train["y"])
    tr = 1 - accuracy_score(train["y"], model.predict(train[cols]))
    va = 1 - accuracy_score(val["y"], model.predict(val[cols]))
    return tr, va


def run(tag, numeric):
    cols = numeric + categorical
    print("\n" + "=" * 70)
    print(f"Logistic regression, feature set: {tag} ({len(cols)} features)")
    print("=" * 70)

    results = {}
    for penalty in ["l2", "l1"]:
        results[penalty] = [errors(numeric, penalty, C) for C in C_VALUES]
        print(f"\n  Penalty {penalty.upper()}:")
        for C, (tr, va) in zip(C_VALUES, results[penalty]):
            print(f"    C = {C:9.4f}   train error {tr:.3f}   validation error {va:.3f}")

    # ---- pick the best (penalty, C): lowest validation error, ties -> stronger regularization ----
    best = None
    for penalty in ["l2", "l1"]:
        for C, (tr, va) in zip(C_VALUES, results[penalty]):
            if best is None or va < best[2] - 1e-12:
                best = (penalty, C, va)
    best_penalty, best_C, best_val_err = best
    print(f"\n  -> selected penalty = {best_penalty.upper()}, C = {best_C:.4g} "
          f"(validation accuracy {1 - best_val_err:.3f})")

    # ---- slide 12: validation error vs C for L2 ----
    tr_l2 = [r[0] for r in results["l2"]]
    va_l2 = [r[1] for r in results["l2"]]
    best_l2_C = C_VALUES[int(np.argmin(va_l2))]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(C_VALUES, tr_l2, "--o", color="#8c8c8c", ms=4, label="Training error")
    ax.plot(C_VALUES, va_l2, "-o", color="#1f5fbf", ms=5, lw=2, label="Validation error")
    ax.scatter([best_l2_C], [min(va_l2)], s=170, facecolors="none", edgecolors="#d62728",
               lw=2, zorder=5, label=f"Best L2: C = {best_l2_C:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("C (larger = weaker regularization)")
    ax.set_ylabel("Error (1 - accuracy)")
    ax.set_title("Logistic regression (L2): validation error vs C")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / f"logreg_C_{tag}.png", dpi=200)
    plt.close(fig)

    # ---- slide 13: L1 vs L2 validation error across C ----
    va_l1 = [r[1] for r in results["l1"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(C_VALUES, va_l2, "-o", color="#1f5fbf", ms=5, lw=2, label="L2 validation error")
    ax.plot(C_VALUES, va_l1, "-s", color="#e67e22", ms=5, lw=2, label="L1 validation error")
    ax.scatter([best_C], [best_val_err], s=170, facecolors="none", edgecolors="#d62728",
               lw=2, zorder=5, label=f"Selected: {best_penalty.upper()}, C = {best_C:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("C (larger = weaker regularization)")
    ax.set_ylabel("Validation error (1 - accuracy)")
    ax.set_title("Logistic regression: L1 vs L2 regularization")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / f"logreg_penalty_{tag}.png", dpi=200)
    plt.close(fig)

    # ---- final model: train + validation, test once ----
    final = make_lr(numeric, best_penalty, best_C)
    final.fit(trainval[cols], trainval["y"])
    p_train, p_test = final.predict(trainval[cols]), final.predict(test[cols])
    print(f"\n  FINAL ({tag}): penalty={best_penalty.upper()}, C={best_C:.4g}")
    print(f"  Train accuracy {accuracy_score(trainval['y'], p_train):.3f}   "
          f"macro-F1 {f1_score(trainval['y'], p_train, average='macro'):.3f}")
    print(f"  Test  accuracy {accuracy_score(test['y'], p_test):.3f}   "
          f"macro-F1 {f1_score(test['y'], p_test, average='macro'):.3f}")
    print("\n  Test classification report:")
    print(classification_report(test["y"], p_test, target_names=["Blue", "Red"], digits=3))

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay(confusion_matrix(test["y"], p_test),
                           display_labels=["Blue", "Red"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Logistic regression ({tag}): test")
    fig.tight_layout()
    fig.savefig(PLOTS / f"logreg_confusion_{tag}.png", dpi=200)
    plt.close(fig)

    # ---- which features push the prediction the most? ----
    names = final.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(final.named_steps["lr"].coef_[0], index=names)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(8)
    print("  Biggest coefficients (positive = pushes toward a RED win):")
    print(top.round(3).to_string())
    print(f"  Features with a nonzero coefficient: {(coefs != 0).sum()} of {len(coefs)}")


run("with_odds", numeric_all)
odds_cols = ["R_odds", "B_odds", "R_ev", "B_ev"]
run("no_odds", [c for c in numeric_all if c not in odds_cols])
print("\nSaved plots to:", PLOTS)
