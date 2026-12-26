# Selected AI/ML Projects

[![Project validation](https://github.com/aaruni99/selected-ai-ml-projects/actions/workflows/project-validation.yml/badge.svg)](https://github.com/aaruni99/selected-ai-ml-projects/actions/workflows/project-validation.yml)

A portfolio of reproducible projects across Generative AI, classical machine learning, healthcare NLP, and model explainability. Each project includes executable code, setup instructions, machine-readable evaluation output, and visual reports.

| Project | Techniques | Evaluation outputs |
|---|---|---|
| [GenAI RAG Knowledge Assistant](./genai-rag-knowledge-assistant/) | Sentence Transformers, ChromaDB, LangGraph | Recall@3, MRR, retrieval-rank chart |
| [Credit Card Fraud Detection](./credit-card-fraud-detection/) | Class-weighted logistic regression, imbalanced learning | ROC-AUC, average precision, confusion matrix, ROC and PR curves |
| [Healthcare Claims Intelligence](./healthcare-claims-intelligence/) | TF-IDF, logistic regression, confidence routing, optional zero-shot transformer | Accuracy, macro-F1, classification report, confusion matrix |
| [Advanced ML & Statistical Modeling](./advanced-ml-statistical-modeling/) | XGBoost, Optuna, SHAP, bootstrap, permutation test, MLflow | CV/test ROC-AUC, bootstrap interval, accuracy, SHAP plot |

## Run and inspect results

See [TESTING.md](./TESTING.md) for commands. GitHub Actions validates all four projects on pushes and pull requests to main. Download generated JSON metrics and charts from the workflow run's **Artifacts** section.

Each project folder includes an executed RESULTS.md where a run has completed, plus machine-readable evaluation output and charts in downloadable GitHub Actions artifacts. See [TESTING.md](./TESTING.md) for commands.

See each project's RESULTS.md for executed metrics where available. All scores are clearly caveated because the datasets and evaluation sets are synthetic/demo-scale.

## Data and responsible interpretation

The fraud and advanced-ML projects use seeded synthetic datasets. Healthcare NLP uses a very small hand-authored synthetic dataset. RAG is evaluated on a tiny hand-authored corpus and query set. These examples demonstrate engineering and evaluation workflows; their scores are not production benchmarks and must not be presented as results on real financial or healthcare data.

**Skills:** Python · scikit-learn · NLP · Hugging Face · ChromaDB · LangGraph · XGBoost · Optuna · SHAP · MLflow
