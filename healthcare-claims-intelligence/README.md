# Healthcare Claims Intelligence

Illustrative claims-text classification with TF-IDF + logistic regression and an optional Hugging Face zero-shot baseline.

## Run baseline
```bash
pip install -r requirements.txt
python train.py
```
## Optional transformer
```bash
pip install transformers torch
python zero_shot.py
```
Low-confidence classifications are routed to REVIEW. All examples are synthetic. This is not a medical or insurance decision tool; real use requires representative labelled data, privacy safeguards, validation and human oversight.