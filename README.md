# Telco Customer Churn Classification

Predicts whether a telecom customer will churn using **KNN**, **Logistic Regression** and **Random Forest** (scikit-learn).

## Project structure

```
telco-churn-classification/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   ├── task01_eda.ipynb        Task 1 - exploratory data analysis
│   ├── task02_models.ipynb     Task 2 - preprocessing, tuning, evaluation
│   └── task03_ethics.ipynb     Task 3 - fairness audit, AI ethics, limitations
├── results/                tables saved by the notebooks (csv / json)
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

1. Install the libraries (use a virtual environment named `venv`; it is git-ignored):

   ```
   pip install -r requirements.txt
   ```

2. Open the notebooks in VS Code or Jupyter and run them **in order: 01 → 02 → 03** (Run All).
3. Notebook 02 takes about 2-3 minutes. Notebook 03 needs the files that 02 saves in `results/`.

The random seed is fixed (42), so results are reproducible.

## Summary of method

- **Cleaning:** 11 blank `TotalCharges` values (new customers, tenure 0) set to 0; `customerID` dropped.
- **Features added:** `n_addon_services`, `avg_monthly_spend`, `charge_vs_history`, `tenure_group`.
- **Split and preprocessing:** stratified 80/20 split; scaling and one-hot encoding inside a scikit-learn `Pipeline`.
- **Two settings per model:** default vs tuned hyperparameters (5-fold CV, F1 of the churn class).
- **Metrics:** precision, recall, F1, ROC-AUC, PR-AUC and confusion matrices.

## Results

| Model | Setting | F1 | ROC-AUC |
|---|---|---|---|
| Random Forest | Tuned | 0.635 | 0.843 |
| Logistic Regression | Tuned | 0.620 | 0.840 |
| KNN | Tuned | 0.589 | 0.827 |
