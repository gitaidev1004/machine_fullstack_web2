"""
notebooks/08_roc_analysis.py
2.3 심화 — ROC 곡선, AUC, Precision-Recall 곡선 분석

실행: python notebooks/08_roc_analysis.py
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from model.text_preprocessor import preprocess_text

print("=" * 55)
print("  ROC 곡선 & AUC 분석")
print("=" * 55)

# ── 데이터
data_path = Path("data/raw/sms_spam.csv")
if data_path.exists():
    df = pd.read_csv(data_path, encoding="latin-1",
                     usecols=[0,1], names=["label","text"], skiprows=1)
else:
    spam_t = ["Win FREE prize!", "Claim reward!", "FREE money!", "URGENT offer!"] * 60
    ham_t  = ["Hello friend", "See you tomorrow", "Call me later", "Dinner tonight?"] * 100
    df = pd.DataFrame({
        "label": ["spam"]*len(spam_t) + ["ham"]*len(ham_t),
        "text":  spam_t + ham_t,
    }).sample(frac=1, random_state=42).reset_index(drop=True)

df["label_enc"]  = (df["label"] == "spam").astype(int)
df["text_clean"] = df["text"].apply(preprocess_text)

X_tr, X_te, y_tr, y_te = train_test_split(
    df["text_clean"], df["label_enc"],
    test_size=0.2, random_state=42, stratify=df["label_enc"]
)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)),
    ("clf",   MultinomialNB(alpha=0.1)),
])
pipe.fit(X_tr, y_tr)

y_prob = pipe.predict_proba(X_te)[:, 1]
y_pred = pipe.predict(X_te)

# ──────────────────────────────────────
# 1. ROC 곡선
# ──────────────────────────────────────
fpr, tpr, thresholds = roc_curve(y_te, y_prob)
auc_score = roc_auc_score(y_te, y_prob)

# Youden's J 최적 임계값
J        = tpr - fpr
best_idx  = np.argmax(J)
best_thr  = thresholds[best_idx]

print(f"\nAUC: {auc_score:.4f}")
print(f"최적 임계값 (Youden's J): {best_thr:.4f}")
print(f"  → TPR={tpr[best_idx]:.4f}  FPR={fpr[best_idx]:.4f}")

auc_grade = ("우수 (Excellent)" if auc_score >= 0.90 else
             "양호 (Good)"      if auc_score >= 0.80 else
             "보통 (Fair)"      if auc_score >= 0.70 else "미흡 (Poor)")
print(f"  → 등급: {auc_grade}")

# ──────────────────────────────────────
# 2. 임계값별 성능 변화
# ──────────────────────────────────────
from sklearn.metrics import precision_score, recall_score, f1_score

print("\n[임계값별 성능 변화]")
print(f"  {'Threshold':10s}  {'Precision':10s}  {'Recall':8s}  {'F1':8s}")
print("-" * 42)
for thr in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    y_pred_t = (y_prob >= thr).astype(int)
    pr = precision_score(y_te, y_pred_t, zero_division=0)
    rc = recall_score(y_te, y_pred_t, zero_division=0)
    f1 = f1_score(y_te, y_pred_t, zero_division=0)
    mark = " ← 기본" if thr == 0.5 else ""
    print(f"  {thr:10.1f}  {pr:10.4f}  {rc:8.4f}  {f1:8.4f}{mark}")

# ──────────────────────────────────────
# 3. 시각화
# ──────────────────────────────────────
prec_pr, rec_pr, thresh_pr = precision_recall_curve(y_te, y_prob)
ap_score = average_precision_score(y_te, y_prob)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# ROC 곡선
axes[0].plot(fpr, tpr, color="steelblue", lw=2,
              label=f"MultinomialNB (AUC={auc_score:.4f})")
axes[0].plot([0,1],[0,1], "k--", lw=1, label="무작위 분류기")
axes[0].scatter(fpr[best_idx], tpr[best_idx], color="red", zorder=5, s=80,
                 label=f"최적 임계값 ({best_thr:.3f})")
axes[0].set_xlabel("False Positive Rate (1 - 특이도)")
axes[0].set_ylabel("True Positive Rate (재현율)")
axes[0].set_title("ROC 곡선")
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].fill_between(fpr, tpr, alpha=0.1, color="steelblue")

# Precision-Recall 곡선
axes[1].plot(rec_pr, prec_pr, color="darkorange", lw=2,
              label=f"AP={ap_score:.4f}")
axes[1].axhline(y=df["label_enc"].mean(), color="k", linestyle="--",
                 label=f"무작위 기준선 ({df['label_enc'].mean():.3f})")
axes[1].set_xlabel("재현율 (Recall)")
axes[1].set_ylabel("정밀도 (Precision)")
axes[1].set_title("Precision-Recall 곡선")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Confusion Matrix (기본 임계값 0.5)
cm   = confusion_matrix(y_te, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["정상(ham)", "스팸(spam)"])
disp.plot(cmap="Blues", ax=axes[2], colorbar=False)
axes[2].set_title("Confusion Matrix (threshold=0.5)")

plt.tight_layout()
plt.savefig("notebooks/08_roc_analysis.png", dpi=150)
print("\n그래프 저장: notebooks/08_roc_analysis.png")
plt.show()
