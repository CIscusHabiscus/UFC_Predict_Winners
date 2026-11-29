"""
Stage 2: Exploratory data analysis (EDA) -> plots for slides 3, 4 and 5.

Run:  python3 stage2_eda.py   (ufc-master.csv must be in the same folder)
Plots are saved in a new folder called 'plots' next to this script.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save plots to files instead of opening windows
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)

# ---- Load and clean (same steps as Stage 1) ----
df = pd.read_csv(HERE / "ufc-master.csv", parse_dates=["date"])
df = df[df["Winner"].isin(["Red", "Blue"])].copy()      # drop draws / no contests
df = df.sort_values("date").reset_index(drop=True)
print("Fights:", len(df))


# ---- Plot 1: class distribution (slide 3) ----
counts = df["Winner"].value_counts()
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Red", "Blue"], [counts["Red"], counts["Blue"]], color=["#c0392b", "#2c5aa0"])
for i, name in enumerate(["Red", "Blue"]):
    ax.text(i, counts[name] + 50, f"{counts[name]:,}\n({counts[name] / counts.sum():.1%})", ha="center")
ax.set_ylabel("Number of fights")
ax.set_title("Class distribution: fight winner")
ax.set_ylim(0, counts.max() * 1.18)
fig.tight_layout()
fig.savefig(PLOTS / "eda_class_distribution.png", dpi=200)
plt.close(fig)


# ---- Plot 2: how often does the betting favorite win? (slide 4) ----
# American odds: the NEGATIVE number is the favorite (e.g. -300 beats +250).
odds = df.dropna(subset=["R_odds", "B_odds"]).copy()
odds["favorite_is_red"] = odds["R_odds"] < odds["B_odds"]
odds["favorite_won"] = odds["favorite_is_red"] == (odds["Winner"] == "Red")
overall = odds["favorite_won"].mean()
print(f"Favorite wins {overall:.1%} of {len(odds)} fights that have odds")

# the favorite's own odds (so bigger favorites have more negative numbers)
odds["favorite_odds"] = np.where(odds["favorite_is_red"], odds["R_odds"], odds["B_odds"])
bins = [-5000, -400, -250, -170, -130, 0]
labels = ["-400 or shorter", "-400 to -250", "-250 to -170", "-170 to -130", "-130 to even"]
odds["bucket"] = pd.cut(odds["favorite_odds"], bins=bins, labels=labels)
rate = odds.groupby("bucket", observed=True)["favorite_won"].agg(["mean", "size"])
print(rate.round(3))

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.bar(rate.index.astype(str), rate["mean"] * 100, color="#27ae60")
ax.axhline(overall * 100, color="black", ls="--", lw=1, label=f"Overall: {overall:.1%}")
ax.set_ylabel("Favorite wins (%)")
ax.set_xlabel("Favorite's odds")
ax.set_title("Heavier favorites win more often")
ax.legend(loc="lower right")
plt.setp(ax.get_xticklabels(), rotation=20)
fig.tight_layout()
fig.savefig(PLOTS / "eda_favorite_win_rate.png", dpi=200)
plt.close(fig)


# ---- Plot 3: do age / reach / experience gaps matter? (slide 5) ----
# We compute the gaps ourselves as Red minus Blue so the sign is always clear.
# (The dataset's own *_dif columns are not consistent for some columns.)
df["age_gap"] = df["R_age"] - df["B_age"]
df["reach_gap"] = df["R_Reach_cms"] - df["B_Reach_cms"]
df["wins_gap"] = df["R_wins"] - df["B_wins"]
df["red_won"] = (df["Winner"] == "Red").astype(int)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
for ax, col, title in zip(
    axes,
    ["age_gap", "reach_gap", "wins_gap"],
    ["Age gap (Red - Blue, years)", "Reach gap (Red - Blue, cm)", "Wins gap (Red - Blue)"],
):
    groups = [df.loc[df["Winner"] == "Red", col].dropna(), df.loc[df["Winner"] == "Blue", col].dropna()]
    ax.boxplot(groups, tick_labels=["Red wins", "Blue wins"], showfliers=False)
    ax.set_title(title, fontsize=9)
    print(f"{col}: average when Red wins = {groups[0].mean():.2f}, "
          f"when Blue wins = {groups[1].mean():.2f}, "
          f"correlation with 'Red won' = {df[col].corr(df['red_won']):.3f}")
fig.tight_layout()
fig.savefig(PLOTS / "eda_feature_differences.png", dpi=200)
plt.close(fig)

print("\nSaved plots to:", PLOTS)
