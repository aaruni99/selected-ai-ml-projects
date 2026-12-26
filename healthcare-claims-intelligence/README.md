# Healthcare Claims Intelligence

A small text-classification demonstration for routing synthetic claim descriptions into illustrative categories. It includes a TF-IDF + logistic regression baseline and an optional Hugging Face zero-shot script.

## Run the supervised baseline
```bash
pip install -r requirements.txt
python train.py
```

## Optional zero-shot baseline
```bash
pip install transformers torch
python zero_shot.py
```
The first transformer run downloads facebook/bart-large-mnli and may require substantial memory.

## Evaluation outputs
train.py writes results/metrics.json and results/confusion_matrix.png. It reports accuracy, macro-F1 and per-class precision/recall/F1. It also demonstrates a confidence threshold that routes uncertain sample descriptions to REVIEW.

## Limitations and responsible use
The supervised dataset contains only 15 hand-authored synthetic descriptions, with a very small held-out split. Metrics are a smoke test of the pipeline and are statistically unstable. The sample labels are illustrative, not clinical or insurance policy labels. This is not a medical tool or an automated coverage decision system. Real use requires representative labelled data, privacy controls, bias analysis, calibration and human review.
