"""
ch03/02_pca_comparison.py
PCA 적용 전/후 모델 성능 비교 실습
— 고차원 합성 데이터에서 정확도 및 학습 시간 비교
"""

import numpy as np
import time
import matplotlib.pyplot as plt
import os
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline

os.makedirs("outputs", exist_ok=True)


# ════════════════════════════════════════════════════
# 1. 고차원 합성 데이터 생성 (500차원, 2000샘플)
# ════════════════════════════════════════════════════
print("고차원 합성 데이터 생성 중...")
X_high, y_high = make_classification(
    n_samples=2000,
    n_features=500,
    n_informative=50,
    n_redundant=200,
    n_classes=3,
    n_clusters_per_class=1,
    random_state=42
)
print(f"고차원 데이터 shape: {X_high.shape}")


# ════════════════════════════════════════════════════
# 2. 파이프라인 정의 및 교차검증
# ════════════════════════════════════════════════════
configs = {
    "PCA 없음 (500차원)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=1000, random_state=42,
                                      solver="saga"))
    ]),
    "PCA 90% EVR": Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=0.90, random_state=42)),
        ("clf",    LogisticRegression(max_iter=1000, random_state=42,
                                      solver="saga"))
    ]),
    "PCA 50차원": Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=50, random_state=42)),
        ("clf",    LogisticRegression(max_iter=1000, random_state=42,
                                      solver="saga"))
    ]),
    "PCA 20차원": Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=20, random_state=42)),
        ("clf",    LogisticRegression(max_iter=1000, random_state=42,
                                      solver="saga"))
    ]),
    "PCA 5차원": Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=5, random_state=42)),
        ("clf",    LogisticRegression(max_iter=1000, random_state=42,
                                      solver="saga"))
    ]),
}

cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n" + "=" * 65)
print(f"{'구성':<25} | {'정확도(±std)':<18} | {'시간(초)':>8}")
print("=" * 65)

for name, pipe in configs.items():
    t0     = time.time()
    scores = cross_val_score(pipe, X_high, y_high,
                             cv=cv, scoring="accuracy", n_jobs=-1)
    elapsed = time.time() - t0
    results[name] = {
        "mean": scores.mean(),
        "std":  scores.std(),
        "time": elapsed
    }
    print(f"{name:<25} | "
          f"{scores.mean():.4f} ±{scores.std():.4f}   | "
          f"{elapsed:>8.2f}초")

print("=" * 65)


# ════════════════════════════════════════════════════
# 3. 결과 시각화
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("PCA 차원 축소 — 성능 vs 학습 시간", fontsize=13, fontweight="bold")

names  = list(results.keys())
means  = [results[n]["mean"] for n in names]
stds   = [results[n]["std"]  for n in names]
times  = [results[n]["time"] for n in names]

# ── 정확도 비교
ax1 = axes[0]
bars = ax1.barh(names, means, xerr=stds, color="steelblue",
                alpha=0.8, capsize=4, edgecolor="white")
ax1.set_xlabel("정확도 (Accuracy)")
ax1.set_title("5-Fold CV 정확도 비교")
ax1.set_xlim(0, 1.05)
for bar, v in zip(bars, means):
    ax1.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
             f"{v:.4f}", va="center", fontsize=9)
ax1.grid(True, alpha=0.3, axis="x")

# ── 학습 시간 비교
ax2 = axes[1]
bars2 = ax2.barh(names, times, color="coral",
                 alpha=0.8, edgecolor="white")
ax2.set_xlabel("학습 시간 (초)")
ax2.set_title("학습 시간 비교")
for bar, v in zip(bars2, times):
    ax2.text(v + 0.1, bar.get_y() + bar.get_height() / 2,
             f"{v:.2f}s", va="center", fontsize=9)
ax2.grid(True, alpha=0.3, axis="x")

plt.tight_layout()
plt.savefig("outputs/pca_comparison.png", dpi=150, bbox_inches="tight")
print("\n[저장] outputs/pca_comparison.png")
plt.show()


# ════════════════════════════════════════════════════
# 4. PCA 주성분 수 자동 선택 (n_components=float)
# ════════════════════════════════════════════════════
from sklearn.preprocessing import StandardScaler

scaler_demo = StandardScaler()
X_s = scaler_demo.fit_transform(X_high)

for target_evr in [0.80, 0.90, 0.95, 0.99]:
    pca_auto = PCA(n_components=target_evr, random_state=42)
    pca_auto.fit(X_s)
    print(f"EVR >= {target_evr:.0%} → "
          f"필요 주성분 수: {pca_auto.n_components_}개 "
          f"(실제 EVR: {pca_auto.explained_variance_ratio_.sum():.4f})")

print("\n✅ 02_pca_comparison.py 완료")
