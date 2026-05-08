# ============================================================
# Santander 고객 만족도 (불균형 분류, AUC 최적화)
# ============================================================
import numpy as np
import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, average_precision_score

np.random.seed(42)
n_snt = 10000  # 축소 버전

n_dis = int(n_snt * 0.04)
n_sat = n_snt - n_dis

# 불만족 고객(4%) 생성
X_sat = np.random.randn(n_sat, 100) * 0.5
X_dis = np.random.randn(n_dis, 100) * 0.5 + 0.3
for f in [0, 5, 10, 20, 50]:
    X_dis[:, f] += np.random.normal(1.5, 0.5, n_dis)
# 상수 특성 추가 (실제 데이터 특징)
X_sat[:, 60:80] = 0
X_dis[:, 60:80] = 0

X_snt = np.vstack([X_sat, X_dis])
y_snt = np.array([0]*n_sat + [1]*n_dis)

print(f"데이터: {X_snt.shape}  불만족 비율: {y_snt.mean()*100:.1f}%")

# 상수 특성 제거
sel = VarianceThreshold(threshold=0.0)
X_f = sel.fit_transform(X_snt)
print(f"VarianceThreshold 후: {X_f.shape[1]}개 특성 (원래 {X_snt.shape[1]}개)")

X_tr, X_te, y_tr, y_te = train_test_split(
    X_f, y_snt, test_size=0.2, stratify=y_snt, random_state=42)
X_tr2, X_val, y_tr2, y_val = train_test_split(
    X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=42)

lgb_snt = lgb.LGBMClassifier(
    n_estimators=500, learning_rate=0.05, num_leaves=63,
    max_depth=7, min_data_in_leaf=30,
    feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=5,
    is_unbalance=True, verbose=-1, random_state=42, n_jobs=-1,
)
lgb_snt.fit(X_tr2, y_tr2, eval_set=[(X_val, y_val)], eval_metric="auc",
            callbacks=[lgb.early_stopping(30, verbose=False),
                       lgb.log_evaluation(100)])

y_proba = lgb_snt.predict_proba(X_te)[:,1]
auc     = roc_auc_score(y_te, y_proba)
ap      = average_precision_score(y_te, y_proba)

print(f"\n[Santander 불균형 분류]")
print(f"  ROC-AUC         : {auc:.4f}")
print(f"  Average Precision: {ap:.4f}")
print(f"  최적 라운드     : {lgb_snt.best_iteration_}")

# 5-Fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = cross_val_score(lgb_snt, X_f, y_snt, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"\n5-Fold CV AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
