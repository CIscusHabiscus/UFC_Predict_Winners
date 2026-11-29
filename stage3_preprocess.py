"""
Stage 3: Features, cleaning, missing values, encoding, scaling and the time-based split.
(slides 6 and 7)

Run:  python3 stage3_preprocess.py
Needs ufc_data.py and ufc-master.csv in the same folder.
"""

import pandas as pd
from ufc_data import load_data, feature_lists, split_by_date, make_preprocessor

df = load_data()
numeric, categorical = feature_lists(df)

# ---- 1. Which features are we using? ----
print(f"Features: {len(numeric)} numeric + {len(categorical)} categorical = {len(numeric) + len(categorical)}")
print("Categorical features:", categorical)

# ---- 2. Rank features (0 = champion, 1-15 = ranked, blank = unranked) ----
print("\nRed fighter ranked at fight time:", f"{df['R_is_ranked'].mean():.1%}",
      "| Blue fighter ranked:", f"{df['B_is_ranked'].mean():.1%}")
print("better_rank values:", df["better_rank"].value_counts().to_dict())

# ---- 3. Time-based split ----
train, val, test = split_by_date(df)
print("\nChronological split:")
for name, part in [("Train", train), ("Validation", val), ("Test", test)]:
    print(f"  {name:<10}: {len(part):5d} fights ({len(part) / len(df):.1%}), "
          f"{part['date'].min().date()} to {part['date'].max().date()}, "
          f"Red wins {part['y'].mean():.1%}")

# ---- 4. Missing values in the chosen features (training set only) ----
miss = (train[numeric + categorical].isna().mean() * 100).sort_values(ascending=False)
miss = miss[miss > 0]
print(f"\nColumns with missing values in the training set: {len(miss)}")
print(miss.head(8).round(1).to_string())

# ---- 5. Fit the preprocessing on TRAIN only, then apply it to validation and test ----
tree_prep = make_preprocessor(numeric, categorical, scale=False)   # decision tree: no scaling needed
lr_prep = make_preprocessor(numeric, categorical, scale=True)      # logistic regression: scaled

X_train_tree = tree_prep.fit_transform(train[numeric + categorical])
X_val_tree = tree_prep.transform(val[numeric + categorical])
X_test_tree = tree_prep.transform(test[numeric + categorical])
X_train_lr = lr_prep.fit_transform(train[numeric + categorical])

print("\nAfter preprocessing:")
print("  Train matrix:", X_train_tree.shape, "(rows, columns after one-hot + missing flags)")
print("  Validation  :", X_val_tree.shape)
print("  Test        :", X_test_tree.shape)

# ---- 6. Check that scaling worked (mean ~0, std ~1 on the training data) ----
scaled_numeric = X_train_lr[:, :len(numeric)]
print(f"\nScaled numeric columns (train): mean = {scaled_numeric.mean():.3f}, std = {scaled_numeric.std():.3f}")

# ---- 7. Sanity check: no blanks left after preprocessing ----
print("Any NaN left in the processed training matrix?", bool(pd.isna(X_train_tree).any()))
