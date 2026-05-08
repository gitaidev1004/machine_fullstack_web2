"""
notebooks/02_gaussiannb_scratch.py
2.1 심화 — NumPy만으로 GaussianNB 직접 구현

실행: python notebooks/02_gaussiannb_scratch.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score


# ──────────────────────────────────────
# 직접 구현한 GaussianNB
# ──────────────────────────────────────
class NaiveBayesFromScratch:
    """
    GaussianNB 직접 구현 (교육용)

    수식:
        P(C|X) ∝ P(C) × ∏ P(xᵢ|C)
        P(xᵢ|C) = 정규분포(xᵢ; μ_c, σ²_c)
    """

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes_    = np.unique(y)
        self.n_classes_  = len(self.classes_)
        n_features       = X.shape[1]

        self.priors_ = np.zeros(self.n_classes_)   # P(C)
        self.means_  = np.zeros((self.n_classes_, n_features))  # μ_c
        self.vars_   = np.zeros((self.n_classes_, n_features))  # σ²_c

        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.priors_[i] = X_c.shape[0] / X.shape[0]
            self.means_[i]  = X_c.mean(axis=0)
            self.vars_[i]   = X_c.var(axis=0) + 1e-9   # 수치 안정성

        print("[NaiveBayesFromScratch.fit 완료]")
        for i, c in enumerate(self.classes_):
            print(f"  클래스 {c}: 사전확률={self.priors_[i]:.4f}, "
                  f"평균={self.means_[i].round(2)}")
        return self

    def _log_likelihood(self, x: np.ndarray,
                        mean: np.ndarray, var: np.ndarray) -> float:
        """log P(X|C) — 정규분포 로그 우도"""
        return -0.5 * np.sum(np.log(2 * np.pi * var) + ((x - mean) ** 2) / var)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_posteriors = []
        for x in X:
            lp = np.array([
                np.log(self.priors_[i]) +
                self._log_likelihood(x, self.means_[i], self.vars_[i])
                for i in range(self.n_classes_)
            ])
            # log-sum-exp 안정화
            lp     -= lp.max()
            proba   = np.exp(lp)
            proba  /= proba.sum()
            log_posteriors.append(proba)
        return np.array(log_posteriors)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ──────────────────────────────────────
# 검증: 직접 구현 vs scikit-learn 비교
# ──────────────────────────────────────
print("=" * 55)
print("  GaussianNB 직접 구현 vs scikit-learn 비교")
print("=" * 55)

iris = load_iris()
X_tr, X_te, y_tr, y_te = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)

# 직접 구현
my_nb = NaiveBayesFromScratch().fit(X_tr, y_tr)

# scikit-learn
sk_nb = GaussianNB(var_smoothing=1e-9).fit(X_tr, y_tr)

acc_my = accuracy_score(y_te, my_nb.predict(X_te))
acc_sk = accuracy_score(y_te, sk_nb.predict(X_te))

print(f"\n[정확도 비교]")
print(f"  직접 구현     : {acc_my:.4f}")
print(f"  scikit-learn  : {acc_sk:.4f}")
print(f"  차이          : {abs(acc_my - acc_sk):.6f}")

print("\n[예측 확률 비교 — 처음 5개 샘플]")
proba_my = my_nb.predict_proba(X_te[:5])
proba_sk = sk_nb.predict_proba(X_te[:5])

for i in range(5):
    print(f"\n  샘플 {i+1}")
    print(f"    직접 구현   : {proba_my[i].round(4)}")
    print(f"    scikit-learn: {proba_sk[i].round(4)}")
    diff = np.abs(proba_my[i] - proba_sk[i]).max()
    print(f"    최대 차이   : {diff:.6f}")
