# Credit Card Fraud Detection

Imbalanced binary classification using synthetic transaction-like data and class-weighted logistic regression.

## Run
```bash
pip install -r requirements.txt
python train.py
```
Reports ROC-AUC, PR-AUC, confusion matrix and precision/recall/F1. Stratified splitting preserves class prevalence. The 0.5 threshold is only a baseline; choose a threshold using validation data and the cost of false positives/negatives. Synthetic data only: metrics do not represent real-world fraud performance.