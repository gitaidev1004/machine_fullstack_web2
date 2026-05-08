"""
notebooks/07_cross_validation.py
2.3 심화 — 5-Fold 층화 교차 검증 및 Laplace Smoothing 최적화

실행: python notebooks/07_cross_validation.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import (
    StratifiedKFold, cross_validate, GridSearchCV
)
from model.text_preprocessor import preprocess_text

print("=" * 55)
print("  5-Fold 층화 교차 검증 및 alpha 최적화")
print("=" * 55)

# ── 데이터
data_path = Path("data/raw/sms_spam.csv")
if data_path.exists():
    df = pd.read_csv(data_path, encoding="latin-1",
                     usecols=[0,1], names=["label","text"], skiprows=1)
else:
    spam_t = ["Win FREE prize!", "Claim reward!", "FREE money!", "URGENT offer!"] * 60
    ham_t  = ["Hello friend", "See you soon", "Call me later", "Dinner tonight?"] * 100
    df = pd.DataFrame({
        "label": ["spam"]*len(spam_t) + ["ham"]*len(ham_t),
        "text":  spam_t + ham_t,
    }).sample(frac=1, random_state=42).reset_index(drop=True)

df["label_enc"]  = (df["label"] == "spam").astype(int)
df["text_clean"] = df["text"].apply(preprocess_text)
X = df["text_clean"].values
y = df["label_enc"].values

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)),
    ("clf",   MultinomialNB(alpha=0.1)),
])

# ──────────────────────────────────────
# 1. 5-Fold 교차 검증
# ──────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = cross_validate(
    pipe, X, y, cv=cv,
    scoring=["accuracy","precision_weighted","recall_weighted","f1_weighted"],
    return_train_score=True, n_jobs=-1,
)

print("\n" + "=" * 55)
print("  5-Fold 층화 교차 검증 결과 (alpha=0.1)")
print("=" * 55)
metrics_map = {
    "accuracy":           "Accuracy",
    "precision_weighted": "Precision",
    "recall_weighted":    "Recall",
    "f1_weighted":        "F1-Score",
}
for key, label in metrics_map.items():
    test_scores  = cv_results[f"test_{key}"]
    train_scores = cv_results[f"train_{key}"]
    print(f"  {label:12s}: 검증={test_scores.mean():.4f}±{test_scores.std():.4f}  "
          f"훈련={train_scores.mean():.4f}")

overfit_gap = cv_results["train_accuracy"].mean() - cv_results["test_accuracy"].mean()
print(f"\n  과적합 지수 (훈련-검증 차이): {overfit_gap:.4f}")
if overfit_gap < 0.02:
    print("  → 과적합 없음. 모델이 잘 일반화됩니다.")
elif overfit_gap < 0.05:
    print("  → 경미한 과적합. 정규화 강화를 고려하세요.")
else:
    print("  → 과적합 의심. 특성 수를 줄이거나 alpha를 높이세요.")

# ──────────────────────────────────────
# 2. Laplace Smoothing (alpha) 최적값 탐색
# ──────────────────────────────────────
print("\n[GridSearchCV] alpha 최적값 탐색 중...")
param_grid = {"clf__alpha": [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]}
grid = GridSearchCV(pipe, param_grid, cv=5,
                    scoring="f1_weighted", n_jobs=-1, verbose=0)
grid.fit(X, y)

best_alpha = grid.best_params_["clf__alpha"]
best_score = grid.best_score_
print(f"  최적 alpha: {best_alpha}")
print(f"  최적 CV F1: {best_score:.4f}")

# ── 시각화
alphas     = param_grid["clf__alpha"]
mean_scores = -(-grid.cv_results_["mean_test_score"])   # 부호 그대로
std_scores  = grid.cv_results_["std_test_score"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# alpha vs CV F1
axes[0].errorbar(alphas, mean_scores, yerr=std_scores,
                  fmt="o-", capsize=5, color="steelblue", label="CV F1")
axes[0].axvline(best_alpha, color="red", linestyle="--",
                 label=f"최적 alpha={best_alpha}")
axes[0].set_xscale("log")
axes[0].set_xlabel("alpha (log scale)")
axes[0].set_ylabel("CV F1-Score (weighted)")
axes[0].set_title("Laplace Smoothing 파라미터 최적화")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 폴드별 Accuracy
fold_accs = cv_results["test_accuracy"]
axes[1].bar(range(1, 6), fold_accs, color="steelblue", alpha=0.8)
axes[1].axhline(fold_accs.mean(), color="red", linestyle="--",
                 label=f"평균={fold_accs.mean():.4f}")
axes[1].set_xlabel("Fold")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("5-Fold 교차 검증 — 폴드별 Accuracy")
axes[1].set_xticks(range(1, 6))
axes[1].set_ylim(fold_accs.min() - 0.01, 1.0)
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)
for i, v in enumerate(fold_accs):
    axes[1].text(i+1, v+0.002, f"{v:.4f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig("notebooks/07_cross_validation.png", dpi=150)
print("\n그래프 저장: notebooks/07_cross_validation.png")
plt.show()
