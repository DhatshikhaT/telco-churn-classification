Telco Customer Churn Classification

Predicts whether a telecom customer will churn using KNN, Logistic Regression and Random Forest.
Project structure
```
telco-churn-ml/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   ├── 01_eda.ipynb        Task 1 - exploratory data analysis
│   ├── 02_models.ipynb     Task 2 - preprocessing, tuning, evaluation
│   └── 03_ethics.ipynb     Task 3 - fairness audit, AI ethics, limitations
├── results/                tables saved by the notebooks (csv / json)
├── requirements.txt
├── .gitignore
└── README.md
```
How to run
`pip install -r requirements.txt` (use a virtual environment named `venv`; it is git-ignored)
Open the notebooks in VS Code / Jupyter and run them in order: 01 → 02 → 03 (Run All).
Notebook 02 takes about 2-3 minutes. Notebook 03 needs the files that 02 saves in `results/`.
The random seed is fixed (42), so results are reproducible.

Summary of method

Cleaning: 11 blank `TotalCharges` (new customers, tenure 0) set to 0; `customerID` dropped.
Features added: `n_addon_services`, `avg_monthly_spend`, `charge_vs_history`, `tenure_group`.
Stratified 80/20 split; scaling + one-hot encoding inside a scikit-learn `Pipeline`.
Two settings per model: default vs tuned hyperparameters (5-fold CV, F1 of churn class).
Metrics: precision, recall, F1, ROC-AUC, PR-AUC, confusion matrices.
