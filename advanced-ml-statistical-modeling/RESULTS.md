# Executed results

**GitHub Actions run:** [Run #11](https://github.com/aaruni99/selected-ai-ml-projects/actions/runs/51964661437)  
**Environment:** GitHub-hosted Ubuntu runner, Python 3.11  
**Dataset:** 2,500 seeded scikit-learn synthetic rows; 625-row held-out test set. Optuna selected parameters using 3-fold CV on the training partition.

| Metric | Observed value |
|---|---:|
| Best 3-fold CV ROC-AUC | 0.9747 |
| Held-out test ROC-AUC | 0.9784 |
| Bootstrap 95% interval for test ROC-AUC | [0.9647, 0.9892] |
| Test accuracy | 0.9456 |
| Paired permutation p-value vs logistic-regression accuracy | 0.00020 |

The run generated a SHAP summary plot and logged parameters and metrics to MLflow. The workflow artifact includes metrics.json and shap_summary.png.

**Interpretation limit:** These are genuine outputs from the reproducible script, but the dataset is synthetic and deliberately generated for classification. The metrics and p-value do not establish performance or statistical significance on a real application. Replicate the workflow on an appropriate real dataset before drawing substantive conclusions.
