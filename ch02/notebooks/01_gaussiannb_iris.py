"""
notebooks/01_gaussiannb_iris.py
2.2절 — GaussianNB 기초 실습 (Iris 데이터셋)

실행: python notebooks/01_gaussiannb_iris.py
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

print("=" * 55)
print("  GaussianNB 기초 실습 — Iris 데이터셋")
print("=" * 55)

# ──────────────────────────────────────
# 1. 데이터 로드 및 탐색
# ──────────────────────────────────────
iris = load_iris(as_frame=True)
df   = iris.frame

print(f"\n데이터 크기: {df.shape}")
print(f"클래스: {list(iris.target_names)}")
print(f"\n[기초 통계]")
print(df.describe().round(2))

# ──────────────────────────────────────
# 2. 특성 / 타겟 분리 및 분할
# ──────────────────────────────────────
X = df.drop("target", axis=1).values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n훈련: {X_train.shape[0]}개  |  테스트: {X_test.shape[0]}개")

# ──────────────────────────────────────
# 3. GaussianNB 학습
# ──────────────────────────────────────
gnb = GaussianNB(var_smoothing=1e-9)
gnb.fit(X_train, y_train)

print("\n[학습된 파라미터]")
for i, cls in enumerate(iris.target_names):
    print(f"\n  클래스: {cls}")
    print(f"  사전 확률 P(C)  : {gnb.class_prior_[i]:.4f}")
    print(f"  특성별 평균 μ_c : {gnb.theta_[i].round(3)}")
    print(f"  특성별 분산 σ²_c: {gnb.var_[i].round(3)}")

# ──────────────────────────────────────
# 4. 예측 및 확률 출력
# ──────────────────────────────────────
y_pred  = gnb.predict(X_test)
y_proba = gnb.predict_proba(X_test)

print("\n[샘플별 예측 확률 — 처음 8개]")
header = f"{'실제':>12} {'예측':>12} {'setosa':>10} {'versicolor':>12} {'virginica':>10}"
print(header)
print("-" * 60)
for i in range(8):
    actual = iris.target_names[y_test[i]]
    pred   = iris.target_names[y_pred[i]]
    proba  = y_proba[i]
    mark   = "✓" if actual == pred else "✗"
    print(f"  {mark} {actual:>10} {pred:>12} {proba[0]:>10.4f} {proba[1]:>12.4f} {proba[2]:>10.4f}")

# ──────────────────────────────────────
# 5. 성능 평가
# ──────────────────────────────────────
acc = accuracy_score(y_test, y_pred)
print(f"\n전체 정확도: {acc:.4f}")
print("\n[분류 보고서]")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ──────────────────────────────────────
# 6. Confusion Matrix 시각화
# ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Confusion Matrix
cm   = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=iris.target_names)
disp.plot(cmap="Blues", ax=axes[0], colorbar=False)
axes[0].set_title(f"GaussianNB Confusion Matrix (Acc={acc:.3f})")

# 클래스별 사전 확률 시각화
axes[1].bar(iris.target_names, gnb.class_prior_,
            color=["steelblue", "salmon", "seagreen"])
axes[1].set_ylabel("사전 확률 P(C)")
axes[1].set_title("클래스별 사전 확률")
axes[1].set_ylim(0, 0.5)
for i, v in enumerate(gnb.class_prior_):
    axes[1].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=11)

plt.tight_layout()
plt.savefig("notebooks/01_gaussiannb_iris_result.png", dpi=150)
print("\nConusion Matrix 저장: notebooks/01_gaussiannb_iris_result.png")
plt.show()
