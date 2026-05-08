"""
notebooks/09_class_imbalance.py
2.4 심화 — 클래스 불균형 처리 및 ComplementNB 실습

실행: python notebooks/09_class_imbalance.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.naive_bayes import MultinomialNB, ComplementNB, BernoulliNB
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report,
)
from model.text_preprocessor import preprocess_text

print("=" * 60)
print("  클래스 불균형 처리 및 임계값 조정 실습")
print("=" * 60)

# ── 데이터 로드
data_path = Path("data/raw/sms_spam.csv")
if data_path.exists():
    df = pd.read_csv(data_path, encoding="latin-1",
                     usecols=[0, 1], names=["label", "text"], skiprows=1)
else:
    # 불균형 비율(1:6)의 데모 데이터
    spam_t = ["Win FREE prize now!", "Claim your reward!", "FREE money today!",
               "URGENT offer expires!", "You have won cash prize!"] * 40
    ham_t  = ["Hello friend how are you", "See you at the meeting tomorrow",
               "Please send me the report", "Dinner tonight at 7pm?",
               "Call me when you get home", "Happy birthday wishes"] * 140
    df = pd.DataFrame({
        "label": ["spam"]*len(spam_t) + ["ham"]*len(ham_t),
        "text":  spam_t + ham_t,
    }).sample(frac=1, random_state=42).reset_index(drop=True)

df["label_enc"]  = (df["label"] == "spam").astype(int)
df["text_clean"] = df["text"].apply(preprocess_text)

total = len(df)
spam  = df["label_enc"].sum()
ham   = total - spam
print(f"\n[데이터 현황]")
print(f"  전체: {total:,}건")
print(f"  스팸: {spam:,}건 ({spam/total*100:.1f}%)")
print(f"  정상: {ham:,}건  ({ham/total*100:.1f}%)")
print(f"  불균형 비율: 1:{ham//spam}")

X_tr, X_te, y_tr, y_te = train_test_split(
    df["text_clean"], df["label_enc"],
    test_size=0.2, random_state=42, stratify=df["label_enc"]
)

# ──────────────────────────────────────
# 1. 기본 MultinomialNB (불균형 무시)
# ──────────────────────────────────────
print("\n" + "=" * 60)
print("  1. 기본 MultinomialNB")
print("=" * 60)
pipe_base = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)),
    ("clf",   MultinomialNB(alpha=0.1)),
])
pipe_base.fit(X_tr, y_tr)
y_pred_base = pipe_base.predict(X_te)
print(classification_report(y_te, y_pred_base, target_names=["정상","스팸"]))

# ──────────────────────────────────────
# 2. ComplementNB (불균형 특화)
# ──────────────────────────────────────
print("=" * 60)
print("  2. ComplementNB (불균형 데이터 특화)")
print("=" * 60)
pipe_cnb = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)),
    ("clf",   ComplementNB(alpha=0.1, norm=True)),
])
pipe_cnb.fit(X_tr, y_tr)
y_pred_cnb = pipe_cnb.predict(X_te)
print(classification_report(y_te, y_pred_cnb, target_names=["정상","스팸"]))

# ──────────────────────────────────────
# 3. 임계값 조정 (기본 0.5 → 다양한 값)
# ──────────────────────────────────────
print("=" * 60)
print("  3. 임계값 조정에 따른 성능 변화")
print("=" * 60)
y_prob = pipe_base.predict_proba(X_te)[:, 1]

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
print(f"\n  {'Threshold':>10}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}  {'Accuracy':>10}")
print("  " + "-" * 52)

results = []
for thr in thresholds:
    y_t  = (y_prob >= thr).astype(int)
    prec = precision_score(y_te, y_t, zero_division=0)
    rec  = recall_score(y_te, y_t, zero_division=0)
    f1   = f1_score(y_te, y_t, zero_division=0)
    acc  = accuracy_score(y_te, y_t)
    mark = " ← 기본" if thr == 0.5 else ""
    print(f"  {thr:>10.1f}  {prec:>10.4f}  {rec:>8.4f}  {f1:>8.4f}  {acc:>10.4f}{mark}")
    results.append({"thr": thr, "prec": prec, "rec": rec, "f1": f1, "acc": acc})

print("\n  → 임계값을 낮추면 재현율(Recall) 증가, 정밀도(Precision) 감소")
print("  → 스팸 필터는 FP(정상→스팸 오분류) 최소화가 중요 → 임계값 높이기 권장")

# ──────────────────────────────────────
# 4. 모델 비교 시각화
# ──────────────────────────────────────
def score_dict(y_true, y_pred):
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0, average="weighted"),
        "Recall":    recall_score(y_true, y_pred, zero_division=0, average="weighted"),
        "F1-Score":  f1_score(y_true, y_pred, zero_division=0, average="weighted"),
    }

scores_compare = {
    "MultinomialNB": score_dict(y_te, y_pred_base),
    "ComplementNB":  score_dict(y_te, y_pred_cnb),
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 모델 비교 막대
metrics_list = ["Accuracy", "Precision", "Recall", "F1-Score"]
x     = np.arange(len(metrics_list))
width = 0.35
colors_bar = ["steelblue", "darkorange"]

for j, (name, sc) in enumerate(scores_compare.items()):
    offset = (j - 0.5) * width
    bars = axes[0].bar(x + offset, [sc[m] for m in metrics_list],
                        width, label=name, color=colors_bar[j], alpha=0.85)
    axes[0].bar_label(bars, fmt="%.4f", padding=2, fontsize=8)

axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics_list)
axes[0].set_ylim(0.8, 1.05)
axes[0].set_title("MultinomialNB vs ComplementNB")
axes[0].set_ylabel("Score")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

# 임계값 변화 곡선
thr_vals = [r["thr"] for r in results]
axes[1].plot(thr_vals, [r["prec"] for r in results], "o-", label="Precision", color="steelblue")
axes[1].plot(thr_vals, [r["rec"]  for r in results], "s-", label="Recall",    color="salmon")
axes[1].plot(thr_vals, [r["f1"]   for r in results], "^-", label="F1-Score",  color="seagreen")
axes[1].axvline(0.5, color="gray", linestyle="--", alpha=0.6, label="기본 임계값(0.5)")
axes[1].set_xlabel("분류 임계값 (threshold)")
axes[1].set_ylabel("Score")
axes[1].set_title("임계값에 따른 성능 변화")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_xlim(0.15, 0.85)

plt.tight_layout()
plt.savefig("notebooks/09_class_imbalance.png", dpi=150)
print("\n그래프 저장: notebooks/09_class_imbalance.png")
plt.show()
