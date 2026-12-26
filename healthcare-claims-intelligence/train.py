from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROWS = [
("Physician consultation and outpatient clinic visit","outpatient"),
("Follow-up appointment with specialist","outpatient"),
("Routine primary care evaluation","outpatient"),
("Emergency room treatment after accident","emergency"),
("Ambulance transport and urgent stabilization","emergency"),
("Emergency department trauma care","emergency"),
("Hospital admission for surgical procedure","inpatient"),
("Overnight hospital room and board charges","inpatient"),
("Inpatient discharge summary","inpatient"),
("Prescription medicine reimbursement","pharmacy"),
("Retail pharmacy prescription receipt","pharmacy"),
("Medication dispensing fee","pharmacy"),
("Blood test and pathology laboratory service","diagnostics"),
("MRI scan and radiology imaging","diagnostics"),
("X-ray imaging procedure","diagnostics"),
]

def main():
    frame = pd.DataFrame(ROWS, columns=["text", "category"])
    x_train, x_test, y_train, y_test = train_test_split(
        frame.text, frame.category, test_size=0.33, stratify=frame.category, random_state=7)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, predictions, labels=model.classes_)
    out = Path("results"); out.mkdir(exist_ok=True)
    metrics = {"dataset": "15 hand-authored synthetic claim descriptions",
        "random_state": 7, "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "labels": list(model.classes_), "confusion_matrix": cm.tolist(),
        "classification_report": report}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=model.classes_).plot(
        ax=ax, xticks_rotation=35, colorbar=False)
    ax.set_title("Healthcare claims category classification")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=160)
    examples = ["Hospital admission for overnight surgery",
        "Prescription medicine receipt", "Unclear service with missing details"]
    for text, probs in zip(examples, model.predict_proba(examples)):
        i = probs.argmax()
        label = model.classes_[i] if probs[i] >= 0.55 else "REVIEW"
        print(f"{text} => {label} (confidence={probs[i]:.3f})")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"Saved metrics and confusion matrix to {out}/")
    print("WARNING: tiny synthetic dataset; results are not evidence of real claims performance.")

if __name__ == "__main__":
    main()
