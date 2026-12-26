# Healthcare Claims Intelligence

A text-classification demonstration for routing synthetic claim descriptions into illustrative categories. It includes a TF-IDF + logistic regression baseline and an optional Hugging Face zero-shot script.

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
train.py generates 200 programmatically varied synthetic descriptions (40 per class), uses a stratified 80/20 split, and writes results/metrics.json and results/confusion_matrix.png. It reports accuracy, macro-F1 and per-class precision/recall/F1. A confidence threshold routes uncertain examples to REVIEW.

See the [executed results report](https://github.com/aaruni99/selected-ai-ml-projects/blob/main/healthcare-claims-intelligence/RESULTS.md) for observed CI metrics and the important synthetic-data caveat.

## Limitations and responsible use
The corpus is synthetic and generated from category-specific text patterns, so its held-out scores measure this controlled demonstration rather than generalization to real claims. It may overstate performance because the vocabulary is deliberately class-specific. This is not a medical tool or an automated coverage decision system. Real use requires representative labelled data, privacy controls, bias analysis, calibration and human review.
