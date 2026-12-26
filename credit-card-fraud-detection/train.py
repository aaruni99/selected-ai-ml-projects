from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, precision_recall_curve,
    roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def main():
    X, y = make_classification(n_samples=12000, n_features=24, n_informative=8,
        n_redundant=4, weights=[0.985, 0.015], flip_y=0.002,
        class_sep=1.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42))
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    predictions = (scores >= 0.5).astype(int)
    roc_auc = roc_auc_score(y_test, scores)
    pr_auc = average_precision_score(y_test, scores)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    out = Path("results"); out.mkdir(exist_ok=True)
    metrics = {"dataset": "sklearn.make_classification synthetic data",
        "random_state": 42, "n_samples": int(len(y)), "test_samples": int(len(y_test)),
        "positive_prevalence_test": float(y_test.mean()), "threshold": 0.5,
        "roc_auc": float(roc_auc), "average_precision_pr_auc": float(pr_auc),
        "confusion_matrix_labels_0_1": cm.tolist(), "classification_report": report}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ConfusionMatrixDisplay(cm).plot(ax=axes[0], colorbar=False)
    axes[0].set_title("Confusion matrix (threshold = 0.50)")
    fpr, tpr, _ = roc_curve(y_test, scores)
    precision, recall, _ = precision_recall_curve(y_test, scores)
    axes[1].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[1].plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[1].legend(); axes[1].grid(alpha=.25)
    axes[2].plot(recall, precision, label=f"Average precision = {pr_auc:.3f}")
    axes[2].axhline(y=float(y_test.mean()), linestyle="--", label="Prevalence baseline")
    axes[2].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    axes[2].legend(); axes[2].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "evaluation_plots.png", dpi=160)
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC (average precision): {pr_auc:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:\n", cm)
    print("Classification report:\n", classification_report(y_test, predictions, zero_division=0))
    print(f"Saved machine-readable metrics and plot to {out}/")
    print("NOTE: scores are from reproducible synthetic data, not real transaction data.")

if __name__ == "__main__":
    main()
