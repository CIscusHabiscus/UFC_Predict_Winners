"""
Stage 6: Model comparison (slide 15)

Refits the two final models with the hyperparameters chosen on the VALIDATION set in
Stages 4 and 5, evaluates them once on the test set, and compares them with the two
baselines. Also gives a 95% bootstrap confidence interval for each accuracy and for the
difference between models, so you can say what is a real gap and what is noise.

Run:  python3 -W ignore stage6_compare.py
Needs ufc_data.py and ufc-master.csv in the same folder. Outputs go to ./plots and ./results
"""

import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ufc_data import HERE, load_data, feature_lists, split_by_date, make_preprocessor

RANDOM_STATE = 42
PLOTS = HERE / "plots"
RESULTS = HERE / "results"
PLOTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# Hyperparameters selected on the validation set (Stage 4 and Stage 5 output)
TREE_PARAMS = {"with_odds": dict(max_depth=4, min_samples_leaf=100),
               "no_odds": dict(max_depth=4, min_samples_leaf=50)}
LR_PARAMS = {"with_odds": dict(C=10 ** -4.5), "no_odds": dict(C=1e-4)}    # 3.162e-05 and 1e-4, L2

df = load_data()
numeric_all, categorical = feature_lists(df)
train, val, test = split_by_date(df)
trainval = pd.concat([train, val])
odds_cols = ["R_odds", "B_odds", "R_ev", "B_ev"]
feature_sets = {"with_odds": numeric_all,
                "no_odds": [c for c in numeric_all if c not in odds_cols]}

SKLEARN_VERSION = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
l2_args = {"l1_ratio": 0.0} if SKLEARN_VERSION >= (1, 8) else {"penalty": "l2"}


def fit_predict(kind, tag):
    numeric = feature_sets[tag]
    cols = numeric + categorical
    if kind == "Decision tree":
        model = Pipeline([("prep", make_preprocessor(numeric, categorical, scale=False)),
                          ("m", DecisionTreeClassifier(random_state=RANDOM_STATE, **TREE_PARAMS[tag]))])
    else:
        model = Pipeline([("prep", make_preprocessor(numeric, categorical, scale=True)),
                          ("m", LogisticRegression(solver="liblinear", max_iter=5000,
                                                   random_state=RANDOM_STATE,
                                                   **LR_PARAMS[tag], **l2_args))])
    model.fit(trainval[cols], trainval["y"])
    return model.predict(test[cols])


y = test["y"].to_numpy()
preds = {}
for kind in ["Decision tree", "Logistic regression"]:
    for tag in ["with_odds", "no_odds"]:
        preds[(kind, tag)] = fit_predict(kind, tag)

# ---- baselines ----
always_red = np.ones(len(test), dtype=int)
has_odds = test[["R_odds", "B_odds"]].notna().all(axis=1).to_numpy()
favorite = (test["R_odds"] < test["B_odds"]).to_numpy().astype(int)     # NaN odds -> False (only used where odds exist)

# ---- results table ----
rows = [{"Model": "Always predict Red", "Features": "-",
         "Accuracy": accuracy_score(y, always_red), "Macro-F1": f1_score(y, always_red, average="macro")},
        {"Model": "Betting favorite", "Features": "odds only",
         "Accuracy": accuracy_score(y[has_odds], favorite[has_odds]),
         "Macro-F1": f1_score(y[has_odds], favorite[has_odds], average="macro")}]
for (kind, tag), p in preds.items():
    rows.append({"Model": kind, "Features": tag.replace("_", " "),
                 "Accuracy": accuracy_score(y, p), "Macro-F1": f1_score(y, p, average="macro")})
table = pd.DataFrame(rows)

# ---- bootstrap: 95% interval for each accuracy, and for differences between models ----
rng = np.random.default_rng(RANDOM_STATE)
N, B = len(y), 4000
idx = rng.integers(0, N, size=(B, N))


def boot_acc(p, mask=None):
    ok = (p == y).astype(float)
    if mask is not None:
        ok = np.where(mask, ok, np.nan)
        return np.nanmean(np.where(mask[idx], ok[idx], np.nan), axis=1)
    return ok[idx].mean(axis=1)


lo_hi = []
for _, r in table.iterrows():
    if r["Model"] == "Always predict Red":
        a = boot_acc(always_red)
    elif r["Model"] == "Betting favorite":
        a = boot_acc(favorite, has_odds)
    else:
        a = boot_acc(preds[(r["Model"], r["Features"].replace(" ", "_"))])
    lo_hi.append((np.percentile(a, 2.5), np.percentile(a, 97.5)))
table["CI low"] = [l for l, _ in lo_hi]
table["CI high"] = [h for _, h in lo_hi]

pd.set_option("display.width", 140)
print("\nTest-set results (1,141 fights; 'Betting favorite' uses only fights that have odds)")
print(table.round(3).to_string(index=False))
table.round(4).to_csv(RESULTS / "model_comparison.csv", index=False)


def diff_ci(a_pred, b_pred, label):
    d = ((a_pred == y).astype(float) - (b_pred == y).astype(float))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    verdict = "clear difference" if (lo > 0 or hi < 0) else "within noise (interval includes 0)"
    print(f"  {label:<58} {d.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")


print("\nDifference in test accuracy, with 95% bootstrap interval:")
lr_o, tr_o = preds[("Logistic regression", "with_odds")], preds[("Decision tree", "with_odds")]
lr_n, tr_n = preds[("Logistic regression", "no_odds")], preds[("Decision tree", "no_odds")]
diff_ci(lr_o, tr_o, "Logistic regression - Decision tree (with odds)")
diff_ci(lr_n, tr_n, "Logistic regression - Decision tree (no odds)")
diff_ci(lr_o, lr_n, "With odds - no odds (logistic regression)")
diff_ci(tr_o, tr_n, "With odds - no odds (decision tree)")
# vs favorite on the fights that have odds
mask = has_odds
d = (lr_o == y).astype(float) - (favorite == y).astype(float)
d = np.where(mask, d, np.nan)
boots = np.nanmean(np.where(mask[idx], d[idx], np.nan), axis=1)
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"  {'Logistic regression (with odds) - Betting favorite':<58} {np.nanmean(d):+.3f}  "
      f"[{lo:+.3f}, {hi:+.3f}]  {'clear difference' if (lo > 0 or hi < 0) else 'within noise (interval includes 0)'}")

# ---- slide 15 chart: accuracy and macro-F1 side by side ----
labels = ["Always Red", "Betting\nfavorite",
          "Tree\n(no odds)", "Log. reg.\n(no odds)", "Tree\n(with odds)", "Log. reg.\n(with odds)"]
order = [("Always predict Red", "-"), ("Betting favorite", "odds only"),
         ("Decision tree", "no odds"), ("Logistic regression", "no odds"),
         ("Decision tree", "with odds"), ("Logistic regression", "with odds")]
sel = [table[(table.Model == m) & (table.Features == f)].iloc[0] for m, f in order]
acc = [s["Accuracy"] for s in sel]
f1 = [s["Macro-F1"] if s["Model"] != "Betting favorite" else np.nan for s in sel]
err = [[a - s["CI low"] for a, s in zip(acc, sel)], [s["CI high"] - a for a, s in zip(acc, sel)]]

x = np.arange(len(labels))
w = 0.38
fig, ax = plt.subplots(figsize=(9, 4.8))
b1 = ax.bar(x - w / 2, acc, w, yerr=err, capsize=3, color="#1f5fbf", label="Accuracy (95% interval)")
b2 = ax.bar(x + w / 2, f1, w, color="#e67e22", label="Macro-F1")
for rect, v, s_ in zip(b1, acc, sel):
    ax.text(rect.get_x() + rect.get_width() / 2, s_["CI high"] + 0.008, f"{v:.3f}", ha="center", fontsize=8)
for rect, v in zip(b2, f1):
    if not np.isnan(v):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=8)
ax.axhline(acc[0], color="#8c8c8c", ls="--", lw=1, label="Always-Red accuracy")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0.3, 0.85)
ax.set_ylabel("Test-set score")
ax.set_title("Test-set comparison (1,141 fights from 2024 onward)")
ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3)
fig.tight_layout()
fig.savefig(PLOTS / "model_comparison.png", dpi=200)
plt.close(fig)

print("\nSaved:", PLOTS / "model_comparison.png", "and", RESULTS / "model_comparison.csv")
