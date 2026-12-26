import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=12000, n_features=24, n_informative=8,
    n_redundant=4, weights=[0.985, 0.015], flip_y=0.002, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
model = make_pipeline(StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
model.fit(X_train, y_train)
scores = model.predict_proba(X_test)[:, 1]
pred = (scores >= 0.5).astype(int)
print("ROC-AUC:", round(roc_auc_score(y_test, scores), 4))
print("PR-AUC:", round(average_precision_score(y_test, scores), 4))
print("Confusion matrix [[TN, FP], [FN, TP]]:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, zero_division=0))
print("Positive-class prevalence:", round(float(np.mean(y_test)), 4))
print("Synthetic data; results are illustrative.")
