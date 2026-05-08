# ============================================================
# LightGBM + XGBoost 속도·성능 비교
# ============================================================
import numpy as np
import time
import lightgbm as lgb
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

np.random.seed(42)
X, y = make_classification(n_samples=5000, n_features=20, n_informative=12,
                            n_redundant=4, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, stratify=y_train, random_state=42)

# ── LightGBM ─────────────────────────────────
lgb_clf = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_data_in_leaf=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    lambda_l1=0.1,
    lambda_l2=1.0,
    verbose=-1,
    random_state=42,
    n_jobs=-1,
)
callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)]

t0 = time.time()
lgb_clf.fit(X_train, y_train, eval_set=[(X_val, y_val)],
            eval_metric="auc", callbacks=callbacks)
t_lgb = time.time() - t0

y_pred_lgb  = lgb_clf.predict(X_test)
y_proba_lgb = lgb_clf.predict_proba(X_test)[:,1]
auc_lgb     = roc_auc_score(y_test, y_proba_lgb)

# ── XGBoost ──────────────────────────────────
xgb_clf = xgb.XGBClassifier(
    n_estimators=1000, learning_rate=0.05, max_depth=5,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="auc", early_stopping_rounds=50,
    random_state=42, n_jobs=-1, verbosity=0,
)
t0 = time.time()
xgb_clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
t_xgb = time.time() - t0

y_proba_xgb = xgb_clf.predict_proba(X_test)[:,1]
auc_xgb     = roc_auc_score(y_test, y_proba_xgb)

print("=" * 55)
print("XGBoost vs LightGBM 비교")
print("=" * 55)
print(f"{'':20s} | {'AUC':>8} | {'학습시간(초)':>12} | {'최적 라운드':>10}")
print("-" * 57)
print(f"{'LightGBM':20s} | {auc_lgb:>8.4f} | {t_lgb:>12.2f} | {lgb_clf.best_iteration_:>10}")
print(f"{'XGBoost':20s} | {auc_xgb:>8.4f} | {t_xgb:>12.2f} | {xgb_clf.best_iteration:>10}")
print(f"\nLightGBM이 {t_xgb/t_lgb:.1f}배 빠름")
