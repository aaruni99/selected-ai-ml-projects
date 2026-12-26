from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow, optuna, shap
from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def bootstrap_auc(y, scores, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed); values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], scores[idx]))
    return np.percentile(values, [2.5, 97.5])

def paired_permutation_test(y, pred_a, pred_b, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    differences = (pred_a == y).astype(float) - (pred_b == y).astype(float)
    observed = abs(differences.mean()); extreme = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(differences))
        extreme += abs(np.mean(differences * signs)) >= observed
    return (extreme + 1) / (n_perm + 1)

def main():
    X, y = make_classification(n_samples=2500, n_features=18, n_informative=9,
        n_redundant=4, weights=[0.65, 0.35], random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    def objective(trial):
        params = {"n_estimators": trial.suggest_int("n_estimators", 80, 250),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", .02, .2, log=True),
            "subsample": trial.suggest_float("subsample", .7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", .7, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", .5, 5.0),
            "eval_metric": "logloss", "random_state": 42, "n_jobs": -1}
        return cross_val_score(XGBClassifier(**params), X_train, y_train,
            cv=cv, scoring="roc_auc").mean()
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    model = XGBClassifier(**study.best_params, eval_metric="logloss",
        random_state=42, n_jobs=-1)
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train); baseline.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    pred, baseline_pred = model.predict(X_test), baseline.predict(X_test)
    auc = roc_auc_score(y_test, scores)
    low, high = bootstrap_auc(y_test, scores)
    p_value = paired_permutation_test(y_test, pred, baseline_pred)
    accuracy = accuracy_score(y_test, pred)
    results = {"dataset": "sklearn.make_classification synthetic data",
        "random_state": 42, "n_samples": int(len(y)), "test_samples": int(len(y_test)),
        "best_cv_roc_auc": float(study.best_value), "test_roc_auc": float(auc),
        "test_roc_auc_bootstrap_95ci": [float(low), float(high)],
        "test_accuracy": float(accuracy),
        "paired_permutation_p_vs_logistic_accuracy": float(p_value),
        "best_params": study.best_params}
    out = Path("results"); out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    mlflow.set_experiment("advanced-ml-statistical-modeling")
    with mlflow.start_run():
        mlflow.log_params(study.best_params)
        for key in ["best_cv_roc_auc", "test_roc_auc", "test_accuracy",
                    "paired_permutation_p_vs_logistic_accuracy"]:
            mlflow.log_metric(key, results[key])
        mlflow.log_metrics({"bootstrap_ci_lower": float(low), "bootstrap_ci_upper": float(high)})
        mlflow.log_artifact(str(out / "metrics.json"))
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[:200])
    shap.summary_plot(shap_values, X_test[:200], show=False)
    plt.tight_layout(); plt.savefig(out / "shap_summary.png", dpi=160, bbox_inches="tight")
    print(json.dumps(results, indent=2))
    print(f"Saved metrics and SHAP plot to {out}/; MLflow run logged locally.")
    print("NOTE: synthetic data; metrics are illustrative, not benchmark or production claims.")

if __name__ == "__main__":
    main()
