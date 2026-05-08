"""
notebooks/04_nb_comparison.py
2.2절 — GaussianNB vs MultinomialNB 비교 (뉴스그룹 데이터)

실행: python notebooks/04_nb_comparison.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV

print("=" * 55)
print("  GaussianNB vs MultinomialNB 비교")
print("  (20 뉴스그룹 데이터셋, 4개 카테고리)")
print("=" * 55)

# ──────────────────────────────────────
# 1. 데이터 로드
# ──────────────────────────────────────
categories = [
    "sci.space",
    "rec.sport.baseball",
    "talk.politics.guns",
    "comp.graphics",
]

print("\n데이터 로드 중...")
news_train = fetch_20newsgroups(
    subset="train", categories=categories,
    remove=("headers", "footers", "quotes"),
)
news_test = fetch_20newsgroups(
    subset="test", categories=categories,
    remove=("headers", "footers", "quotes"),
)
print(f"  훈련: {len(news_train.data)}개  |  테스트: {len(news_test.data)}개")
print(f"  카테고리: {news_train.target_names}")

# ──────────────────────────────────────
# 2. MultinomialNB 파이프라인
# ──────────────────────────────────────
print("\n[MultinomialNB 학습 중...]")
pipe_mnb = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000, sublinear_tf=True)),
    ("clf",   MultinomialNB(alpha=0.1)),
])
pipe_mnb.fit(news_train.data, news_train.target)
y_pred_mnb = pipe_mnb.predict(news_test.data)
acc_mnb    = accuracy_score(news_test.target, y_pred_mnb)
print(f"  MultinomialNB 정확도: {acc_mnb:.4f}")
print(classification_report(news_test.target, y_pred_mnb,
      target_names=categories))

# ──────────────────────────────────────
# 3. GaussianNB (밀집 행렬 변환 필요)
# ──────────────────────────────────────
print("[GaussianNB 학습 중 — 특성 수 제한으로 시간 소요]")
tfidf_g   = TfidfVectorizer(max_features=2000)
X_tr_dense = tfidf_g.fit_transform(news_train.data).toarray()
X_te_dense = tfidf_g.transform(news_test.data).toarray()

gnb2       = GaussianNB()
gnb2.fit(X_tr_dense, news_train.target)
y_pred_gnb = gnb2.predict(X_te_dense)
acc_gnb    = accuracy_score(news_test.target, y_pred_gnb)
print(f"  GaussianNB 정확도: {acc_gnb:.4f}")

# ──────────────────────────────────────
# 4. 비교 시각화
# ──────────────────────────────────────
from sklearn.metrics import precision_score, recall_score, f1_score

def scores(y_true, y_pred):
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted"),
        "Recall":    recall_score(y_true, y_pred, average="weighted"),
        "F1-Score":  f1_score(y_true, y_pred, average="weighted"),
    }

sc_mnb = scores(news_test.target, y_pred_mnb)
sc_gnb = scores(news_test.target, y_pred_gnb)

print("\n[성능 비교]")
print(f"  {'지표':12s}  {'MultinomialNB':14s}  {'GaussianNB':12s}")
print("-" * 42)
for k in sc_mnb:
    print(f"  {k:12s}  {sc_mnb[k]:14.4f}  {sc_gnb[k]:12.4f}")
print(f"\n  → 텍스트 데이터에서 MultinomialNB가 {(sc_mnb['Accuracy']-sc_gnb['Accuracy'])*100:.1f}%p 높음")

metrics = list(sc_mnb.keys())
x       = np.arange(len(metrics))
width   = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
bars1 = ax.bar(x - width/2, [sc_mnb[m] for m in metrics], width,
               label="MultinomialNB", color="steelblue", alpha=0.85)
bars2 = ax.bar(x + width/2, [sc_gnb[m]  for m in metrics], width,
               label="GaussianNB",   color="salmon",    alpha=0.85)

ax.set_ylabel("Score")
ax.set_title("MultinomialNB vs GaussianNB — 뉴스그룹 분류 성능 비교")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.05)
ax.legend()
ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=8)
ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=8)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("notebooks/04_nb_comparison.png", dpi=150)
print("\n그래프 저장: notebooks/04_nb_comparison.png")
plt.show()
