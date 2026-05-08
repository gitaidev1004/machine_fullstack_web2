# ============================================================
# GridSearchCV + RandomizedSearchCV
# ============================================================
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                      RandomizedSearchCV, StratifiedKFold)
from sklearn.metrics import roc_auc_score
from scipy.stats import randint, uniform

np.random.seed(42)
X, y = make_classification(n_samples=2000, n_features=15, n_informative=8,
                            random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── GridSearchCV (XGBoost) ────────────────────
param_grid_xgb = {
    "max_depth":        [3, 4, 5, 6],
    "learning_rate":    [0.01, 0.05, 0.1],
    "subsample":        [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "n_estimators":     [200],
}
grid_xgb = GridSearchCV(
    xgb.XGBClassifier(random_state=42, n_jobs=1, verbosity=0),
    param_grid_xgb, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=1,
)
grid_xgb.fit(X_train, y_train)
print(f"[XGBoost GridSearch]")
print(f"  최적 파라미터: {grid_xgb.best_params_}")
print(f"  최적 CV AUC : {grid_xgb.best_score_:.4f}")
auc_gs = roc_auc_score(y_test, grid_xgb.best_estimator_.predict_proba(X_test)[:,1])
print(f"  테스트 AUC  : {auc_gs:.4f}")

# ── RandomizedSearchCV (LightGBM) ────────────
param_dist_lgb = {
    "n_estimators":     randint(100, 500),
    "learning_rate":    uniform(0.01, 0.2),
    "num_leaves":       randint(20, 100),
    "max_depth":        randint(3, 10),
    "min_data_in_leaf": randint(10, 50),
    "feature_fraction": uniform(0.6, 0.4),
    "bagging_fraction": uniform(0.6, 0.4),
    "lambda_l1":        uniform(0, 1),
    "lambda_l2":        uniform(0, 10),
}
rand_lgb = RandomizedSearchCV(
    lgb.LGBMClassifier(verbose=-1, random_state=42, n_jobs=1),
    param_dist_lgb, n_iter=30, cv=cv,
    scoring="roc_auc", n_jobs=-1, verbose=1, random_state=42,
)
rand_lgb.fit(X_train, y_train)
print(f"\n[LightGBM RandomizedSearch]")
print(f"  최적 파라미터: {rand_lgb.best_params_}")
print(f"  최적 CV AUC : {rand_lgb.best_score_:.4f}")
auc_rand = roc_auc_score(y_test, rand_lgb.best_estimator_.predict_proba(X_test)[:,1])
print(f"  테스트 AUC  : {auc_rand:.4f}")
