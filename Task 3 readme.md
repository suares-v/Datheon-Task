# Telco Customer Churn Prediction

An ensemble machine learning project that predicts which telecom customers are likely to cancel their subscription (churn). It trains **Random Forest** and **XGBoost** classifiers on the IBM Telco Customer Churn dataset, balances the classes with **SMOTE**, and evaluates them with **ROC-AUC** (target: > 0.80).

## Results

| Model | 5-fold CV ROC-AUC | Hold-out ROC-AUC (20% test) |
|---|---|---|
| Random Forest | 0.841 ± 0.009 | 0.836 |
| XGBoost | 0.847 ± 0.012 | **0.846** |
| Soft-voting ensemble (average of both) | n/a | 0.843 |

Both models exceed the 0.80 ROC-AUC target. Exact numbers can vary slightly across library versions and machines.

Strongest churn drivers (consistent across both models): month-to-month contract, no online security, no tech support, electronic-check payment, short tenure.

## Repository contents

```
.
├── Telco_Churn_Prediction.ipynb   # Main notebook (code + explanations + outputs)
├── Telco-Customer-Churn.csv       # Dataset (7,043 customers, 21 columns)
├── requirements.txt               # Python dependencies
├── roc_curves.png                 # Generated: ROC curves for all models
├── feature_importance.png         # Generated: top-10 features per model
└── README.md
```

## Installation

**Prerequisites:** Python 3.9 or newer.

```bash
# 1. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

If you use PyCharm, open the project folder, set the interpreter to the virtual environment above, and install the requirements from the interpreter settings or the terminal.

## Usage

1. Place `Telco-Customer-Churn.csv` in the same folder as the notebook (or change `PATH` in the first code cell).
2. Launch Jupyter and run all cells:

```bash
jupyter notebook Telco_Churn_Prediction.ipynb
```

Running the notebook prints CV and hold-out scores, shows the ROC and feature-importance plots inline, and saves them as `roc_curves.png` and `feature_importance.png`.

## Architecture

### End-to-end flow

```
Telco-Customer-Churn.csv
        │
        ▼
┌─────────────────────────────┐
│ 1. Load + clean             │  TotalCharges → numeric, 11 blanks filled with 0
│                             │  drop customerID, Churn → binary target (Yes = 1)
└─────────────┬───────────────┘
              ▼
┌─────────────────────────────┐
│ 2. Stratified 80/20 split   │  preserves the ~26.5% churn rate in both sets
└─────────────┬───────────────┘
              ▼
┌──────────────────────────────────────────────────────────┐
│ 3. Model pipeline (imblearn.Pipeline), one per model     │
│                                                          │
│   ColumnTransformer ──► SMOTE ──► Classifier             │
│   (OneHotEncoder on      (train      (RandomForest or    │
│    categoricals,         folds       XGBoost)            │
│    numerics passed       only)                           │
│    through)                                              │
└─────────────┬────────────────────────────────────────────┘
              ▼
┌─────────────────────────────┐
│ 4. Evaluation               │  5-fold stratified CV on the training set,
│                             │  then ROC-AUC on the untouched 20% hold-out
└─────────────┬───────────────┘
              ▼
┌─────────────────────────────┐
│ 5. Soft-voting ensemble     │  mean of RF and XGBoost churn probabilities
└─────────────┬───────────────┘
              ▼
   ROC curves + top-10 feature importances
```

### Design decisions

| Decision | Reason |
|---|---|
| **SMOTE inside the pipeline** | During cross-validation, resampling happens only on each training fold. Applying SMOTE before splitting would leak synthetic samples into validation data and inflate scores. |
| **Fill blank `TotalCharges` with 0** | All 11 blank rows are customers with `tenure = 0` who have not been billed yet, so 0 is the logically correct value. |
| **`OneHotEncoder(handle_unknown="ignore")`** | New category values at prediction time will not crash the pipeline. |
| **Stratified splits and folds** | The target is imbalanced (about 73% stay, 27% churn), so each split keeps the same class ratio. |
| **ROC-AUC as the metric** | It is threshold-independent and suited to imbalanced classes. |
| **Shallow XGBoost (depth 3, lr 0.05)** | Conservative settings that generalise well on a small tabular dataset. |

### Model configuration

| Parameter | Random Forest | XGBoost |
|---|---|---|
| `n_estimators` | 400 | 300 |
| `max_depth` | 12 | 3 |
| Other | `min_samples_leaf=3` | `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8` |
| Random seed | 42 | 42 |

### Using class weighting instead of SMOTE

Remove the `smote` step from `make_pipe` in the notebook, then set:

- Random Forest: `class_weight="balanced"`
- XGBoost: `scale_pos_weight = (y == 0).sum() / (y == 1).sum()`

## Dataset

The IBM Telco Customer Churn dataset: 7,043 customers with demographics, account information (tenure, contract, payment method, charges), subscribed services, and the `Churn` label.

## Limitations and next steps

- At the default 0.5 threshold, churn recall is about 57–59% and precision about 59–63%. Lower the threshold if the goal is to catch as many churners as possible.
- Hyperparameters were set by hand, not tuned. `GridSearchCV` or `RandomizedSearchCV` over the pipeline is a natural next step.
- Feature importances show which features the models rely on, not causal effects. SHAP values would give more detailed explanations.
- The dataset is a static snapshot; performance on live data should be monitored for drift.
