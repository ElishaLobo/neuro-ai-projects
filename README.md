# 📘 Machine Learning Pipeline Documentation

 1. Overview

This repository implements a complete ML pipeline for classification tasks on structured survey/clinical datasets.  
It is designed for reproducibility, interpretability (via SHAP and feature selection), and robust evaluation.  

The pipeline includes:

- Data Preprocessing: cleaning, exclusion rules, VIF filtering, scaling, imputation.  
- Model Training: Linear models (Logistic Regression L2/L1, ElasticNet), Random Forests, XGBoost.  
- Evaluation: ROC/PR/Calibration/Decision Curve Analysis, bootstrap AUC confidence intervals, ablation studies.  
- Feature Selection: consensus features via RFE, L1 regularization, SHAP.  
- Visualization: SHAP plots, confusion matrices, ROC/PR curves, ablation curves.  
- Gender-specific Analysis: stratified training and interpretation.  



 2. Installation

# 2.1. Python Environment

Recommended: Python 3.10+

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

# 2.2. Required Packages

Install dependencies via pip:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost statsmodels shap joblib
```

# 2.3. Optional (for exporting plots with readable text)

```bash
pip install pillow
```



 3. Project Structure

```
├── data_cleaner.py         # (utility cleaning functions for raw dataset)
├── preprocessing.py        # Data loading, exclusions, cohort summaries, scaling
├── models.py               # Model definitions and tuning
├── evaluation.py           # Evaluation utilities, metrics, ablation sweeps
├── feature_selection.py    # Feature selection with RFE, L1, SHAP
├── plotting.py             # Plotting functions (ROC, PR, SHAP, ablations)
├── main.py                 # Orchestration script (end-to-end pipeline)
├── final_merged_dataset.csv # Input dataset (not provided here)
└── Output/                 # Generated reports, plots, CSVs
```



 4. Module Details

# 4.1. `preprocessing.py`

Handles all data preparation:

- `load_data(path)`: load CSV into pandas DataFrame.  
- `apply_exclusions(df)`: remove leakage-prone features (bullying-related, sum/total/score).  
- `summarize_cohort(df)`: cohort statistics (N, gender split, age mean/sd).  
- `extract_features_and_metadata(df)`: split into X (features), y (labels), ids, gender.  
- `split_data(...)`: stratified train/test split with metadata logging.  
- `compute_vif(X)`: Variance Inflation Factor for multicollinearity.  
- `filter_vif_features(...)`: remove high-VIF features.  
- `scale_data(...)`: impute missing values, standardize continuous variables, preserve binary and skipped columns.  



# 4.2. `models.py`

Defines training functions:

- `train_logistic_regression`: L2 Logistic Regression baseline.  
- `train_logreg_l1_cv`: L1 Logistic Regression with CV (for feature sparsity).  
- `train_elastic_net`: Logistic Regression with ElasticNet penalty.  
- `tune_random_forest`: RandomizedSearchCV over RF hyperparameters.  
- `tune_xgboost`: RandomizedSearchCV over XGB hyperparameters.  



# 4.3. `evaluation.py`

Provides metrics and evaluation utilities:

- `compute_metrics`: accuracy, AUC, F1, sensitivity, specificity, confusion matrix counts.  
- `auc_bootstrap_ci`: bootstrap AUC confidence intervals.  
- `evaluate_model`: fits a model, evaluates on test set, plots confusion matrix.  
- `ablation_sweep`: ablation studies — evaluate model with increasing top-k features.  



# 4.4. `feature_selection.py`

Implements feature selection methods:

- L1 Logistic Regression-based selection.  
- RFE (Recursive Feature Elimination).  
- SHAP-based feature importance (from Random Forest/XGB).  
- Consensus selection across methods.  

Outputs CSVs of selected features, SHAP scores, and consensus lists.



# 4.5. `plotting.py`

Generates all visualizations:

- ROC, Precision-Recall, Calibration curves.  
- Decision Curve Analysis.  
- SHAP bar plots.  
- Confusion matrices.  
- Ablation curves (AUC vs #features).  



# 4.6. `main.py`

The orchestration script — runs the entire pipeline:

1. Load data → exclusions → extract features/metadata.  
2. Stratified split into train/test, save IDs.  
3. Cohort summaries written to CSV.  
4. Train models: Logistic (L2/L1), ElasticNet, RF, XGB.  
5. Evaluate all models on test set → save metrics + plots.  
6. Bootstrap AUC confidence intervals.  
7. Consensus feature selection → SHAP visualizations.  
8. Ablation sweeps for RF/L1.  
9. Gender-specific training and analysis.  
10. Save all outputs under `Output/`.  



 5. Running the Pipeline

Make sure `final_merged_dataset.csv` is in the project root.

Run:

```bash
python main.py
```

Artifacts will appear in the `Output/` directory:

- CSV Reports:  
  - `MODEL_SUMMARY.csv`: performance metrics  
  - `AUC_CI_all_models.csv`: bootstrap AUC CIs  
  - `CONSENSUS.csv`: consensus-selected features  
  - `ABLATION_RF.csv`, `ABLATION_L1.csv`: ablation results  
  - `gender_eval.csv`: gender-specific evaluations  

- Figures:  
  - ROC, PR, calibration, decision curves  
  - Confusion matrices per model/gender  
  - SHAP summary bar plots (full & consensus features)  
  - Ablation AUC vs feature count  

- Metadata:  
  - `run_report.json`: reproducibility info (seed, exclusions, N)  
  - `SPLIT_IDS.json`: train/test subject IDs  



 6. Extending the Pipeline

- Adding new models: Implement training in `models.py`, update `main.py` evaluation loop.  
- Custom exclusions: Adjust regex/flags in `apply_exclusions()`.  
- Feature selection methods: Extend `feature_selection.py` with additional selectors.  
- Visualization: Add new plots in `plotting.py` and hook them in `main.py`.  



 7. Reproducibility Notes

- Random seeds (`SEED=42`) are fixed across models, CV, and bootstrapping.  
- Scaling and imputation are fit only on training data (test transformed).  
- All splits, exclusions, and feature sets are saved for transparency.  
