"""
Stage 1: Load the UFC data and take a first look.

Goal: understand what is in the file before doing anything else.
Run:  python3 stage1_load_inspect.py   (ufc-master.csv must be in the same folder)
"""

from pathlib import Path
import pandas as pd

# 1. Load the CSV. parse_dates turns the 'date' column into real dates
#    (so we can sort and split by time later).
CSV = Path(__file__).resolve().parent / "ufc-master.csv"
df = pd.read_csv(CSV, parse_dates=["date"])

# 2. Size of the data: (rows, columns). Each row is one fight.
print("Shape (rows, columns):", df.shape)

# 3. What kinds of columns do we have?
print("\nColumn types:")
print(df.dtypes.value_counts())

# 4. The target column: who won?
print("\nWinner counts:")
print(df["Winner"].value_counts())

# 5. Date range of the fights.
print("\nFirst fight:", df["date"].min().date(), "  Last fight:", df["date"].max().date())

# 6. Keep only Red/Blue winners (drops the draws and no-contests),
#    then sort the fights from oldest to newest.
df = df[df["Winner"].isin(["Red", "Blue"])].copy()
df = df.sort_values("date").reset_index(drop=True)
print("\nAfter dropping draws/no contests:", df.shape)

# 7. Class distribution as percentages (needed for the problem-type slide).
print("\nClass distribution (%):")
print((df["Winner"].value_counts(normalize=True) * 100).round(1))

# 8. Missing values: which columns have the most blanks?
missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
print("\nColumns with the most missing values (%):")
print(missing_pct.head(10).round(1))
print("\nNumber of columns with ANY missing values:", int((missing_pct > 0).sum()))

# 9. Peek at a few columns for the first 3 fights.
print("\nA few columns from the first 3 fights:")
print(df[["date", "R_fighter", "B_fighter", "R_odds", "B_odds", "weight_class", "Winner"]].head(3))
