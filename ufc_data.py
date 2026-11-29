"""
ufc_data.py: shared data code for every stage (loading, cleaning, features, split, preprocessing).

Keep this file in the same folder as the stage scripts; they import from it.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
UNRANKED = 16          # rank value we give to unranked fighters (ranks run 0-15; 0 = champion)


def load_data(csv_path=None):
    """Load the CSV, clean it and add the target and rank features."""
    df = pd.read_csv(csv_path or HERE / "ufc-master.csv", parse_dates=["date"])

    # keep only fights with a Red or Blue winner (drops 5 draws + 3 no contests)
    df = df[df["Winner"].isin(["Red", "Blue"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    # target: 1 = Red wins, 0 = Blue wins
    df["y"] = (df["Winner"] == "Red").astype(int)

    # fix stray spaces ("Switch " -> "Switch", " Poland" -> "Poland")
    for col in ["R_Stance", "B_Stance", "country"]:
        df[col] = df[col].str.strip()
    df["title_bout"] = df["title_bout"].astype(str)        # True/False treated as a category

    # rank features: 0 = champion, 1-15 = ranked, blank = unranked at that time
    for side in ["R", "B"]:
        rank = df[f"{side}_match_weightclass_rank"]
        df[f"{side}_is_ranked"] = rank.notna().astype(int)
        df[f"{side}_rank"] = rank.fillna(UNRANKED)
    df["better_rank"] = df["better_rank"].fillna("unknown")
    return df


def feature_lists(df):
    """Return (numeric_columns, categorical_columns) for the model."""
    cols = list(df.columns)
    is_fighter_col = lambda c: c[:2] in ("R_", "B_")

    odds = ["R_odds", "B_odds", "R_ev", "B_ev"]
    attributes = [c for c in cols if is_fighter_col(c) and
                  any(c.endswith(s) for s in ["_age", "_Height_cms", "_Reach_cms", "_Weight_lbs"])]
    records = [c for c in cols if is_fighter_col(c) and
               any(k in c for k in ["streak", "_wins", "_losses", "_draw",
                                    "total_rounds", "total_title", "win_by_"])]
    averages = [c for c in cols if is_fighter_col(c) and "_avg_" in c]
    # three of the dataset's gap columns have inconsistent signs, so we leave them out
    bad_gaps = ["age_dif", "loss_dif", "lose_streak_dif"]
    gaps = [c for c in cols if c.endswith("_dif") and c not in bad_gaps]
    ranks = ["R_rank", "B_rank", "R_is_ranked", "B_is_ranked"]

    numeric = odds + attributes + records + averages + gaps + ranks + ["no_of_rounds"]
    categorical = ["R_Stance", "B_Stance", "weight_class", "gender", "title_bout",
                   "country", "better_rank"]
    return numeric, categorical


def split_by_date(df):
    """Chronological split: train <= 2021, validation 2022-2023, test 2024+."""
    train = df[df["date"] < "2022-01-01"]
    val = df[(df["date"] >= "2022-01-01") & (df["date"] < "2024-01-01")]
    test = df[df["date"] >= "2024-01-01"]
    return train, val, test


def make_preprocessor(numeric, categorical, scale):
    """
    Numeric : fill blanks with the training median (+ a 'was missing' flag); optionally standardize.
    Category: fill blanks with the most common value, then one-hot encode.
    Fit this ONLY on training data so nothing from the future leaks in.
    """
    num_steps = [("fill", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
