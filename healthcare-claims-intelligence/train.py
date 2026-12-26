from itertools import product
from pathlib import Path
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

def make_synthetic_claims(seed=7, per_class=40):
    rng = random.Random(seed)
    specs = {
        "outpatient": (
            "Outpatient {visit} with {provider} at {facility} for {purpose}.",
            [["consultation", "follow-up visit", "routine check-up", "specialist visit", "primary care visit"],
             ["physician", "family doctor", "specialist", "general practitioner", "clinic doctor"],
             ["medical clinic", "outpatient centre", "doctor office", "community clinic", "health centre"],
             ["routine evaluation", "minor illness", "care review", "preventive check", "symptom assessment"]]),
        "emergency": (
            "Emergency department {encounter} for {incident}; {response} provided by emergency staff in the {location}.",
            [["urgent assessment", "trauma treatment", "emergency stabilization", "acute care", "rapid evaluation"],
             ["road accident", "serious fall", "sudden chest pain", "severe injury", "acute breathing problem"],
             ["immediate treatment", "urgent monitoring", "emergency intervention", "trauma response", "acute stabilization"],
             ["emergency room", "trauma unit", "urgent care bay", "emergency ward", "ER"]]),
        "inpatient": (
            "Inpatient hospital {admission} for {procedure}; {stay} in the {unit}.",
            [["admission", "hospital stay", "overnight admission", "multi-day admission", "inpatient treatment"],
             ["surgical procedure", "medical treatment", "post-operative care", "complex procedure", "inpatient observation"],
             ["overnight monitoring", "three-day stay", "extended recovery", "ward observation", "continuous nursing care"],
             ["hospital ward", "surgical unit", "medical unit", "inpatient room", "recovery ward"]]),
        "pharmacy": (
            "Pharmacy prescription claim for {medicine}; {dispensing} at the {outlet}, including a {charge}.",
            [["antibiotic medicine", "blood pressure medication", "prescribed pain relief", "diabetes medicine", "prescription tablets"],
             ["prescription dispensing", "medicine supply", "refill processing", "drug dispensing", "prescription fulfilment"],
             ["retail pharmacy", "community chemist", "hospital pharmacy", "local drugstore", "pharmacy counter"],
             ["dispensing fee", "medicine invoice", "prescription receipt", "drug supply charge", "pharmacy bill"]]),
        "diagnostics": (
            "Diagnostic {test} ordered for {indication}; {processing} by the {department}.",
            [["blood test", "MRI scan", "X-ray imaging", "pathology test", "radiology scan"],
             ["clinical investigation", "diagnostic assessment", "specialist referral", "laboratory evaluation", "imaging assessment"],
             ["sample analysis", "radiology imaging", "laboratory processing", "diagnostic imaging", "pathology review"],
             ["diagnostic laboratory", "radiology department", "pathology lab", "imaging centre", "testing unit"]]),
    }
    rows = []
    for label, (template, choices) in specs.items():
        combos = list(product(*choices))
        selected = rng.sample(combos, per_class)
        rows.extend((template.format(**dict(zip(
            ["visit", "provider", "facility", "purpose"] if label == "outpatient" else
            ["encounter", "incident", "response", "location"] if label == "emergency" else
            ["admission", "procedure", "stay", "unit"] if label == "inpatient" else
            ["medicine", "dispensing", "outlet", "charge"] if label == "pharmacy" else
            ["test", "indication", "processing", "department"], values))), label)
            for values in selected)
    rng.shuffle(rows)
    return rows

def main():
    frame = pd.DataFrame(make_synthetic_claims(), columns=["text", "category"])
    x_train, x_test, y_train, y_test = train_test_split(
        frame.text, frame.category, test_size=0.20, stratify=frame.category, random_state=7)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, predictions, labels=model.classes_)
    out = Path("results"); out.mkdir(exist_ok=True)
    metrics = {"dataset": "200 programmatically generated synthetic claim descriptions",
        "random_state": 7, "total_samples": int(len(frame)),
        "test_samples": int(len(y_test)), "samples_per_class": 40,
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
    examples = ["Outpatient physician consultation at clinic",
        "Emergency room trauma stabilization after accident",
        "Prescription medicine refill at pharmacy",
        "MRI diagnostic imaging ordered by specialist"]
    for text, probs in zip(examples, model.predict_proba(examples)):
        i = probs.argmax()
        label = model.classes_[i] if probs[i] >= 0.55 else "REVIEW"
        print(f"{text} => {label} (confidence={probs[i]:.3f})")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"Saved metrics and confusion matrix to {out}/")
    print("WARNING: synthetic text patterns; scores do not establish real claims performance.")

if __name__ == "__main__":
    main()
