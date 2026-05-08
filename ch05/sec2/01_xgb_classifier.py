# ============================================================
# XGBoostClassifier + Early Stopping + 학습 곡선
# ============================================================
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report

np.random.seed(42)
X, y = make_classification(n_samples=5000, n_features=20, n_informative=12,
                            n_redundant=4, class_sep=0.8, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

print(f"훈련:{len(X_train)}  검증:{len(X_val)}  테스트:{len(X_test)}")

# ── XGBoost 학습 (Early Stopping) ─────────────
xgb_clf = xgb.XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    eval_metric="auc",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1,
)
xgb_clf.fit(X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=100)

print(f"\n최적 라운드 : {xgb_clf.best_iteration}")
print(f"최적 검증 AUC: {xgb_clf.best_score:.4f}")

y_pred  = xgb_clf.predict(X_test)
y_proba = xgb_clf.predict_proba(X_test)[:,1]
print(f"\n[XGBoost 테스트 성능]")
print(f"  정확도: {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"  AUC   : {roc_auc_score(y_test, y_proba):.4f}")
print(f"  F1    : {f1_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# ── 학습 곡선 시각화 ──────────────────────────
xgb2 = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05,
                           max_depth=5, subsample=0.8, colsample_bytree=0.8,
                           eval_metric="auc", early_stopping_rounds=30,
                           random_state=42, n_jobs=-1)
xgb2.fit(X_train, y_train, eval_set=[(X_train,y_train),(X_val,y_val)], verbose=False)

train_auc = xgb2.evals_result_["validation_0"]["auc"]
val_auc   = xgb2.evals_result_["validation_1"]["auc"]

plt.figure(figsize=(9, 4))
plt.plot(train_auc, color="steelblue", lw=1.5, label="훈련 AUC", alpha=0.8)
plt.plot(val_auc,   color="salmon",    lw=2,   label="검증 AUC")
plt.axvline(x=xgb2.best_iteration, color="green", linestyle="--", lw=1.5,
            label=f"최적 라운드({xgb2.best_iteration})")
plt.xlabel("Boosting 라운드"); plt.ylabel("AUC")
plt.title("XGBoost 학습 곡선"); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("xgb_learning_curve.png", dpi=150)
plt.show()
