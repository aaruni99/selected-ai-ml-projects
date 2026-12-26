# Executed results

**GitHub Actions run:** [Run #13](https://github.com/aaruni99/selected-ai-ml-projects/actions/runs/51964901393)  
**Environment:** GitHub-hosted Ubuntu runner, Python 3.11  
**Dataset:** 200 programmatically generated synthetic descriptions; 40 held-out examples (8 per category).

| Metric | Observed value |
|---|---:|
| Accuracy | 1.000 |
| Macro-F1 | 1.000 |
| Test examples | 40 |

The confusion matrix was diagonal for this held-out split.

**Critical limitation:** The text generator deliberately uses category-specific vocabulary and templates. This makes the classification task unusually easy and the score is not a credible estimate of performance on real claims. Treat this run as a pipeline smoke test only. A portfolio-grade evaluation needs independently authored examples, a realistic public dataset, grouped/temporal splitting where appropriate, and error analysis on ambiguous claims.

The run's downloadable artifact contains metrics.json and confusion_matrix.png.
