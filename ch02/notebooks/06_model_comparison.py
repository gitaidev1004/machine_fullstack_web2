"""
notebooks/06_model_comparison.py
2.2 심화 — 세 모델(GaussianNB / MultinomialNB / BernoulliNB) 종합 비교 시각화

실행: python notebooks/06_model_comparison.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from model.text_preprocessor import preprocess_text

def get_scores(y_true, y_pred) -> dict:
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall":    recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1-Score":  f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

# ── 데이터
data_path = Path("data/raw/sms_spam.csv")
if data_path.exists():
    df = pd.read_csv(data_path, encoding="latin-1",
                     usecols=[0, 1], names=["label", "text"], skiprows=1)
else:
    spam_t = ["Win FREE prize!", "Claim reward now!", "FREE money!", "URGENT offer!"] * 60
    ham_t  = ["Hello friend", "See you tomorrow", "Call me later", "Dinner at 7?"] * 100
    df = pd.DataFrame({
        "label": ["spam"]*len(spam_t) + ["ham"]*len(ham_t),
        "text":  spam_t + ham_t,
    }).sample(frac=1, random_state=42).reset_index(drop=True)

df["label_enc"]  = (df["label"] == "spam").astype(int)
df["text_clean"] = df["text"].apply(preprocess_text)

X_tr, X_te, y_tr, y_te = train_test_split(
    df["text_clean"], df["label_enc"],
    test_size=0.2, random_state=42, stratify=df["label_enc"])

# ── 세 모델 학습
models = {
    "MultinomialNB\n(TF-IDF)": Pipeline([
        ("vec", TfidfVectorizer(max_features=8000, ngram_range=(1,2), sublinear_tf=True)),
        ("clf", MultinomialNB(alpha=0.1)),
    ]),
    "BernoulliNB\n(Binary)": Pipeline([
        ("vec", CountVectorizer(binary=True, max_features=8000, ngram_range=(1,2))),
        ("clf", BernoulliNB(alpha=0.5)),
    ]),
}

all_scores = {}
for name, pipe in models.items():
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    all_scores[name] = get_scores(y_te, y_pred)
    print(f"[{name.replace(chr(10),' ')}] Acc={all_scores[name]['Accuracy']:.4f}  F1={all_scores[name]['F1-Score']:.4f}")

# ── 시각화
metrics    = ["Accuracy", "Precision", "Recall", "F1-Score"]
model_names = list(all_scores.keys())
colors      = ["steelblue", "salmon"]
x           = np.arange(len(metrics))
width       = 0.35

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 막대 그래프
for j, (name, sc) in enumerate(all_scores.items()):
    offset = (j - 0.5) * width
    bars   = axes[0].bar(x + offset, [sc[m] for m in metrics],
                          width, label=name.replace("\n", " "),
                          color=colors[j], alpha=0.85)
    axes[0].bar_label(bars, fmt="%.3f", padding=2, fontsize=8)

axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics)
axes[0].set_ylim(0.7, 1.08)
axes[0].set_title("모델별 성능 비교 (테스트 세트)")
axes[0].set_ylabel("Score")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

# 레이더 차트
angles    = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles   += angles[:1]

ax_r = plt.subplot(122, projection="polar")
for j, (name, sc) in enumerate(all_scores.items()):
    values  = [sc[m] for m in metrics] + [sc[metrics[0]]]
    ax_r.plot(angles, values, "o-", linewidth=2,
               label=name.replace("\n", " "), color=colors[j])
    ax_r.fill(angles, values, alpha=0.1, color=colors[j])

ax_r.set_thetagrids(np.degrees(angles[:-1]), metrics)
ax_r.set_ylim(0.7, 1.0)
ax_r.set_title("레이더 차트 비교", y=1.08)
ax_r.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))

plt.tight_layout()
plt.savefig("notebooks/06_model_comparison.png", dpi=150)
print("\n그래프 저장: notebooks/06_model_comparison.png")
plt.show()
