import numpy as np
import matplotlib.pyplot as plt
import mlflow, optuna, shap
from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def bootstrap_auc(y, score, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) == 2:
            vals.append(roc_auc_score(y[ix], score[ix]))
    return np.percentile(vals, [2.5, 97.5])

def paired_permutation(y, a, b, n=5000, seed=42):
    rng = np.random.default_rng(seed)
    d = (a == y).astype(float) - (b == y).astype(float)
    observed = abs(d.mean())
    extreme = sum(abs(np.mean(d * rng.choice([-1., 1.], len(d)))) >= observed for _ in range(n))
    return (extreme + 1) / (n + 1)

X, y = make_classification(n_samples=2500, n_features=18, n_informative=9,
    n_redundant=4, weights=[0.65, 0.35], random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

def objective(trial):
    params = dict(n_estimators=trial.suggest_int("n_estimators",80,250),
        max_depth=trial.suggest_int("max_depth",2,6),
        learning_rate=trial.suggest_float("learning_rate",.02,.2,log=True),
        subsample=trial.suggest_float("subsample",.7,1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree",.7,1.0),
        reg_lambda=trial.suggest_float("reg_lambda",.5,5.0),
        eval_metric="logloss", random_state=42, n_jobs=-1)
    return cross_val_score(XGBClassifier(**params), Xtr, ytr, cv=cv, scoring="roc_auc").mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)
model = XGBClassifier(**study.best_params, eval_metric="logloss", random_state=42, n_jobs=-1)
baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(Xtr,ytr); baseline.fit(Xtr,ytr)
score = model.predict_proba(Xte)[:,1]
pred, base_pred = model.predict(Xte), baseline.predict(Xte)
auc = roc_auc_score(yte, score); low, high = bootstrap_auc(yte, score)
p = paired_permutation(yte, pred, base_pred)
print(f"CV ROC-AUC: {study.best_value:.4f}")
print(f"Test ROC-AUC: {auc:.4f}; bootstrap 95% CI [{low:.4f}, {high:.4f}]")
print(f"Test accuracy: {accuracy_score(yte,pred):.4f}; paired permutation p={p:.4f}")
mlflow.set_experiment("advanced-ml-statistical-modeling")
with mlflow.start_run():
    mlflow.log_params(study.best_params)
    mlflow.log_metrics({"cv_roc_auc":study.best_value,"test_roc_auc":auc,
        "test_accuracy":accuracy_score(yte,pred),"bootstrap_low":float(low),
        "bootstrap_high":float(high),"permutation_p":float(p)})
values = shap.TreeExplainer(model).shap_values(Xte[:200])
shap.summary_plot(values, Xte[:200], show=False)
plt.tight_layout(); plt.savefig("shap_summary.png", dpi=160, bbox_inches="tight")
print("Saved shap_summary.png and logged MLflow run.")
