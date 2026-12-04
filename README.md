# Credit Card Default Prediction — Handling Imbalanced Data

How should we rebalance a credit-default dataset before training a classifier? This notebook compares **seven ways of handling class imbalance**. Each method is judged first by **how much it distorts the real distribution of defaulters** (Kolmogorov–Smirnov test). Model accuracy is only used afterwards, as a confirmation.

This is my part (data preprocessing and testing) of a 6-person team project at Institut Polytechnique de Paris (Télécom SudParis).

## Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI, Taiwan, 2005): 30,000 clients, 23 features (credit limit, demographics, 6 months of repayment status, bill and payment amounts). The target is default in the following month.

The classes are imbalanced: **77.9 % no default / 22.1 % default**. See [`data/README.md`](data/README.md) to download the file.

## Method

1. Stratified 80 / 20 train–test split and standardisation. The **test set is never resampled**, so every method is evaluated on the same untouched data.
2. Build 7 training sets: original, random undersampling, random oversampling, SMOTE, ADASYN, BorderlineSMOTE, and `class_weight="balanced"` (no data change).
3. **Main criterion — distribution fidelity:** for each method, compare the resulting minority class with the original minority class, feature by feature, using the two-sample KS statistic.
4. **Secondary check:** train a logistic regression on each training set and compare accuracy, precision, recall, F1 and AUC on the shared test set.

## Results

| Method | Mean KS ↓ | Max KS ↓ | Recall | AUC |
|---|---|---|---|---|
| Original (no rebalancing) | 0 | 0 | 0.240 | 0.708 |
| Random Undersample | 0 | 0 | 0.619 | 0.707 |
| **Random Oversample** | **0.004** | **0.007** | **0.622** | **0.709** |
| SMOTE | 0.041 | 0.111 | 0.628 | 0.710 |
| ADASYN | 0.060 | 0.115 | 0.665 | 0.712 |
| BorderlineSMOTE | 0.066 | 0.152 | 0.677 | 0.711 |
| class_weight balanced | 0 | 0 | 0.620 | 0.708 |

- SMOTE-type methods shift several features noticeably (KS > 0.10 on repayment status `PAY_0` and payment amount `PAY_AMT6`). They create "defaulters" that do not look like real ones.
- Random undersampling keeps the minority distribution unchanged but throws away **13,382 real majority-class rows** (72 % of them).
- **Random oversampling** keeps a near-identical minority distribution and 100 % of the data, so it was chosen for the team's models.
- Downstream, every rebalancing method lifts recall on defaulters from 0.24 to about 0.62–0.68 with similar AUC. The choice between them matters less for accuracy than for how faithful the training data is.

![KS statistic by feature and method](figures/ks_all_methods.png)

| Undersample vs oversample | Model metrics (logistic regression) |
|---|---|
| ![Undersample vs oversample](figures/undersample_vs_oversample.png) | ![Model metrics](figures/model_metrics.png) |

In the full team project, the preprocessed data was then used to compare logistic regression, random forest, XGBoost and a neural network. XGBoost was retained (recall 0.630, AUC 0.774). That modelling part was done by teammates and is not in this repository.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook resampling_comparison.ipynb
```

Processed training and test sets are written to `output/processed_data/`, which git ignores.

## Author

Jinjia YIN — data preprocessing, resampling comparison and testing (team project, 6 members).
