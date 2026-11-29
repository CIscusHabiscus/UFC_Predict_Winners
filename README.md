# UFC Fight Winner Predictor

CS 471 (Artificial Intelligence) final project, CSUSM. Predicts whether the **Red corner** or the **Blue corner**
fighter wins a UFC fight, using only information known before the fight (betting odds, fighter attributes,
career records, striking and grappling averages, and fight setup). This is a binary classification task.

Two models are compared: a **decision tree** and **logistic regression**, each with and without betting odds.

## Data

`ufc-master.csv` is the "UFC-Fight historical data" dataset from Kaggle (7,177 fights, 118 columns, 2010 to 2026).
After dropping 5 draws and 3 no-contests there are 7,169 fights with a Red/Blue winner (Red wins 57.8%).
Outcome columns such as the finish method and fight time are excluded because they are only known after the fight.
74 features are used: 67 numeric and 7 categorical.

## Method

- **Chronological split** (no shuffling, so the model never sees the future):
  train before 2022 (5,018 fights), validation 2022 to 2023 (1,010), test 2024 and later (1,141).
- Hyperparameters are tuned on the validation set only. The final model is retrained on train + validation
  and evaluated once on the test set.
- Preprocessing is fit on training data only: median imputation with missing-value indicators, one-hot encoding
  for categorical columns, and standardization for logistic regression (not needed for the tree).
- Decision tree: tune `max_depth` (1 to 15), then `min_samples_leaf`.
- Logistic regression: tune `C` for L2 and L1 regularization.

## Results (test set, 1,141 fights)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always predict Red (baseline) | 0.550 | 0.355 |
| Betting favorite (baseline, fights with odds) | 0.695 | 0.690 |
| Decision tree, with odds (depth 4, leaf 100) | 0.671 | 0.641 |
| Decision tree, no odds (depth 4, leaf 50) | 0.583 | 0.488 |
| Logistic regression, with odds (L2, C = 3.2e-5) | 0.692 | 0.681 |
| Logistic regression, no odds (L2, C = 1e-4) | 0.620 | 0.567 |

Betting odds carry most of the signal. Logistic regression is somewhat better than the tree, and with odds
it matches (but does not clearly beat) simply picking the betting favorite.

## How to run

```
pip install -r requirements.txt
python3 stage1_load_inspect.py   # look at the data
python3 stage2_eda.py            # exploratory plots  -> plots/
python3 stage3_preprocess.py     # split + preprocessing summary
python3 stage4_tree.py           # decision tree      -> plots/
python3 stage5_logreg.py         # logistic regression -> plots/
python3 stage6_compare.py        # final comparison   -> plots/, results/
```

Each script reads `ufc-master.csv` from the same folder. `ufc_data.py` holds the shared loading, feature, split
and preprocessing code. Stages 4 and 5 take 1 to 3 minutes. Adding `-W ignore` hides scikit-learn warnings.

## Files

| File | Purpose |
|---|---|
| `ufc_data.py` | Shared data loading, feature lists, date split, preprocessing |
| `stage1_load_inspect.py` | First look at the data |
| `stage2_eda.py` | Exploratory data analysis plots |
| `stage3_preprocess.py` | Split and preprocessing summary |
| `stage4_tree.py` | Decision tree tuning, final test result |
| `stage5_logreg.py` | Logistic regression tuning, final test result |
| `stage6_compare.py` | Model comparison with confidence intervals |

## Limitations

- Champions always fight in the Red corner, which partly explains the Red win rate.
- Validation error is very flat for logistic regression, so the chosen `C` is within noise.
- The test period (2024+) has a slightly lower Red win rate (55.0%) than training (58.3%).
