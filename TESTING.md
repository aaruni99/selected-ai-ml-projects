# Reproducible project validation

All projects are configured for Python 3.11. GitHub Actions runs the four project scripts on pushes and pull requests to main.

## Run locally

Run each project from its own folder after installing that folder's requirements:

- `python train.py` in `credit-card-fraud-detection/`
- `python train.py` in `healthcare-claims-intelligence/`
- `python evaluate.py` in `genai-rag-knowledge-assistant/`
- `python experiment.py` in `advanced-ml-statistical-modeling/`

## Results and artifacts

Each run writes machine-readable JSON metrics and visualizations to a local `results/` directory. GitHub Actions uploads these as downloadable workflow artifacts. Results are generated at run time and should not be copied into the resume until the corresponding workflow has completed successfully.

## Important interpretation notes

- Fraud detection and advanced ML use seeded scikit-learn synthetic datasets.
- Healthcare NLP uses a tiny hand-authored synthetic text dataset. Its test metrics are only a pipeline smoke test, not a reliable generalization estimate.
- RAG uses a tiny hand-authored corpus and a small query set. Recall@3 and MRR describe only this demo benchmark.
- No project contains real financial, patient, or personal data.
