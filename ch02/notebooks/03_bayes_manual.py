"""
notebooks/03_bayes_manual.py
2.1 심화 — 베이즈 정리 수동 계산 실습

소규모 예제 데이터로 MultinomialNB가 내부에서
수행하는 계산을 단계별로 직접 수행합니다.

실행: python notebooks/03_bayes_manual.py
"""

import numpy as np

print("=" * 60)
print("  베이즈 정리 수동 계산 실습")
print("=" * 60)

# ──────────────────────────────────────
# 학습 데이터 정의
# ──────────────────────────────────────
# 스팸 2건: 'free money now', 'win free prize'
# 정상 3건: 'hello friend', 'meet me now', 'see you friend'

vocab = ["free", "money", "now", "win", "prize",
         "hello", "friend", "meet", "me", "see", "you"]

spam_counts = {"free": 2, "money": 1, "now": 1, "win": 1, "prize": 1,
               "hello": 0, "friend": 0, "meet": 0, "me": 0, "see": 0, "you": 0}

ham_counts  = {"free": 0, "money": 0, "now": 1, "win": 0, "prize": 0,
               "hello": 1, "friend": 2, "meet": 1, "me": 1, "see": 1, "you": 1}

alpha   = 1            # Laplace smoothing
V       = len(vocab)   # 어휘 크기
n_spam  = sum(spam_counts.values())  # 스팸 총 단어 수
n_ham   = sum(ham_counts.values())   # 정상 총 단어 수

# 사전 확률
P_spam = 2 / 5   # 스팸 2건 / 전체 5건
P_ham  = 3 / 5   # 정상 3건 / 전체 5건

print(f"\n[어휘 크기] {V}개")
print(f"[스팸 총 단어 수] {n_spam}개")
print(f"[정상 총 단어 수] {n_ham}개")
print(f"\n사전 확률 P(spam) = {P_spam:.4f}")
print(f"사전 확률 P(ham)  = {P_ham:.4f}")

# ──────────────────────────────────────
# 예측: 'free prize win'
# ──────────────────────────────────────
test_words = ["free", "prize", "win"]

print(f"\n예측 대상: '{' '.join(test_words)}'")
print("-" * 60)
print(f"  {'단어':>8}  {'P(w|spam)':>12}  {'P(w|ham)':>12}  {'log P(w|spam)':>14}  {'log P(w|ham)':>13}")
print("-" * 60)

log_spam = np.log(P_spam)
log_ham  = np.log(P_ham)

for w in test_words:
    # Laplace smoothing 적용
    p_w_spam = (spam_counts[w] + alpha) / (n_spam + alpha * V)
    p_w_ham  = (ham_counts[w]  + alpha) / (n_ham  + alpha * V)

    log_spam += np.log(p_w_spam)
    log_ham  += np.log(p_w_ham)

    print(f"  {w:>8}  {p_w_spam:>12.6f}  {p_w_ham:>12.6f}"
          f"  {np.log(p_w_spam):>14.4f}  {np.log(p_w_ham):>13.4f}")

print("-" * 60)
print(f"\n  log P(spam|X) = {log_spam:.4f}")
print(f"  log P(ham|X)  = {log_ham:.4f}")

# log-sum-exp 정규화
max_log = max(log_spam, log_ham)
p_spam  = np.exp(log_spam - max_log)
p_ham   = np.exp(log_ham  - max_log)
total   = p_spam + p_ham

p_spam_final = p_spam / total
p_ham_final  = p_ham  / total

print(f"\n[정규화 후 사후 확률]")
print(f"  P(spam | 'free prize win') = {p_spam_final:.4f} ({p_spam_final*100:.1f}%)")
print(f"  P(ham  | 'free prize win') = {p_ham_final:.4f}  ({p_ham_final*100:.1f}%)")
print(f"\n  판정: {'스팸 (SPAM)' if p_spam_final > p_ham_final else '정상 (HAM)'}")

# ──────────────────────────────────────
# scikit-learn 결과와 비교
# ──────────────────────────────────────
print("\n" + "=" * 60)
print("  scikit-learn MultinomialNB 결과와 비교")
print("=" * 60)

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "free money now", "win free prize",     # spam
    "hello friend", "meet me now", "see you friend",  # ham
]
labels = [1, 1, 0, 0, 0]

vec = CountVectorizer(vocabulary={w: i for i, w in enumerate(vocab)})
X   = vec.fit_transform(corpus).toarray()

clf = MultinomialNB(alpha=1.0)
clf.fit(X, labels)

test_doc = vec.transform(["free prize win"]).toarray()
pred  = clf.predict(test_doc)[0]
proba = clf.predict_proba(test_doc)[0]

print(f"\n  scikit-learn 예측: {'스팸' if pred == 1 else '정상'}")
print(f"  P(spam) = {proba[1]:.4f}  |  P(ham) = {proba[0]:.4f}")
print(f"\n  수동 계산  P(spam) = {p_spam_final:.4f}  |  P(ham) = {p_ham_final:.4f}")
print(f"\n  차이: {abs(p_spam_final - proba[1]):.6f} (거의 동일)")
