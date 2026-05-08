"""
notebooks/05_bernoulli_nb.py
2.2 심화 — BernoulliNB 실습 및 MultinomialNB 비교

실행: python notebooks/05_bernoulli_nb.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

from model.text_preprocessor import preprocess_text

print("=" * 55)
print("  BernoulliNB vs MultinomialNB 비교")
print("=" * 55)

# ── 데이터 로드
data_path = Path("data/raw/sms_spam.csv")

if data_path.exists():
    df = pd.read_csv(data_path, encoding="latin-1",
                     usecols=[0, 1], names=["label", "text"], skiprows=1)
else:
    print("[주의] 실제 데이터 없음. 데모 데이터로 실행합니다.")
    spam_t = ["Win FREE prize now! Call immediately!", "Claim your reward!",
               "FREE money today! Urgent offer!", "WINNER! You won cash prize!"] * 50
    ham_t  = ["Hello, how are you?", "See you tomorrow at lunch.",
               "Please send me the report.", "Dinner tonight at 7pm?"] * 100
    df = pd.DataFrame({
        "label": ["spam"] * len(spam_t) + ["ham"] * len(ham_t),
        "text":  spam_t + ham_t,
    }).sample(frac=1, random_state=42).reset_index(drop=True)

df["label_enc"]  = (df["label"] == "spam").astype(int)
df["text_clean"] = df["text"].apply(preprocess_text)

X_tr, X_te, y_tr, y_te = train_test_split(
    df["text_clean"], df["label_enc"],
    test_size=0.2, random_state=42, stratify=df["label_enc"]
)
print(f"훈련: {len(X_tr)}건  |  테스트: {len(X_te)}건")
print(f"스팸 비율: {df['label_enc'].mean()*100:.1f}%")

# ──────────────────────────────────────
# BernoulliNB: 단어 존재 여부 (0/1)
# ──────────────────────────────────────
print("\n[BernoulliNB 학습]")
pipe_bnb = Pipeline([
    ("vec", CountVectorizer(
        binary=True,           # 0/1 이진화
        max_features=8000,
        ngram_range=(1, 2),
    )),
    ("clf", BernoulliNB(alpha=0.5, binarize=None)),
])
pipe_bnb.fit(X_tr, y_tr)
y_pred_bnb = pipe_bnb.predict(X_te)
acc_bnb    = accuracy_score(y_te, y_pred_bnb)
f1_bnb     = f1_score(y_te, y_pred_bnb, average="weighted")
print(f"  Accuracy: {acc_bnb:.4f}  |  F1: {f1_bnb:.4f}")
print(classification_report(y_te, y_pred_bnb, target_names=["정상", "스팸"]))

# ──────────────────────────────────────
# MultinomialNB: 단어 빈도 (TF-IDF)
# ──────────────────────────────────────
print("[MultinomialNB 학습]")
pipe_mnb = Pipeline([
    ("vec", TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )),
    ("clf", MultinomialNB(alpha=0.1)),
])
pipe_mnb.fit(X_tr, y_tr)
y_pred_mnb = pipe_mnb.predict(X_te)
acc_mnb    = accuracy_score(y_te, y_pred_mnb)
f1_mnb     = f1_score(y_te, y_pred_mnb, average="weighted")
print(f"  Accuracy: {acc_mnb:.4f}  |  F1: {f1_mnb:.4f}")
print(classification_report(y_te, y_pred_mnb, target_names=["정상", "스팸"]))

# ──────────────────────────────────────
# 결과 비교 요약
# ──────────────────────────────────────
print("=" * 50)
print("  최종 비교 요약")
print("=" * 50)
print(f"  {'모델':20s}  {'Accuracy':10s}  {'F1-Score':10s}")
print(f"  {'BernoulliNB':20s}  {acc_bnb:10.4f}  {f1_bnb:10.4f}")
print(f"  {'MultinomialNB':20s}  {acc_mnb:10.4f}  {f1_mnb:10.4f}")
winner = "MultinomialNB" if f1_mnb >= f1_bnb else "BernoulliNB"
print(f"\n  → 이 데이터에서는 {winner}가 더 우수합니다.")
print("  (텍스트 빈도 정보가 있을 때 MultinomialNB가 일반적으로 유리)")
