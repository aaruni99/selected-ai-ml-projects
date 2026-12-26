# Executed results

**GitHub Actions run:** [Run #11](https://github.com/aaruni99/selected-ai-ml-projects/actions/runs/51964661437)  
**Environment:** GitHub-hosted Ubuntu runner, Python 3.11  
**Dataset:** 12,000 seeded scikit-learn synthetic rows; 3,000-row stratified test set; positive prevalence 1.57%.

| Metric | Observed value |
|---|---:|
| ROC-AUC | 0.8069 |
| Average precision (PR-AUC) | 0.0680 |
| Positive-class precision at threshold 0.50 | 0.0425 |
| Positive-class recall at threshold 0.50 | 0.7447 |
| Confusion matrix | TN 2165 · FP 788 · FN 12 · TP 35 |

**Interpretation:** At the default threshold, recall is relatively high but precision is very low: only about 4.3% of flagged examples are positive in this experiment. This is a useful demonstration of why accuracy and ROC-AUC alone are insufficient for highly imbalanced classification and why threshold selection must account for review capacity and false-alert cost.

These are genuine outputs from the checked-in script, but the data is synthetic. They are not evidence of real transaction fraud performance. The run's downloadable artifact contains metrics.json and evaluation_plots.png.
