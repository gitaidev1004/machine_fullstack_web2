"""
ch03/01_pca_basics.py
PCA 기초 실습 — 표준화, PCA 적용, 주성분 선택, 2D/3D 시각화
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
import os
import sklearn

# ── 출력 디렉터리 생성
os.makedirs("outputs", exist_ok=True)

# ── 버전 확인
print(f"scikit-learn 버전: {sklearn.__version__}")
print(f"NumPy 버전: {np.__version__}")
print(f"pandas 버전: {pd.__version__}")


# ════════════════════════════════════════════════════
# 1. Iris 데이터셋 로드
# ════════════════════════════════════════════════════
iris = load_iris()
X            = iris.data          # (150, 4): 4개 특성
y            = iris.target        # (150,): 3개 클래스 (0, 1, 2)
feature_names = iris.feature_names
target_names  = iris.target_names

print(f"\n데이터 shape: {X.shape}")
print(f"특성명: {feature_names}")
print(f"클래스명: {target_names}")


# ════════════════════════════════════════════════════
# 2. 표준화 전/후 비교
# ════════════════════════════════════════════════════
print("\n" + "=" * 50)
print("[표준화 전 통계]")
df = pd.DataFrame(X, columns=feature_names)
print(df.describe().round(2))

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n[표준화 후 통계]")
df_scaled = pd.DataFrame(X_scaled, columns=feature_names)
print(df_scaled.describe().round(4))
# 표준화 후: mean ≈ 0, std ≈ 1


# ════════════════════════════════════════════════════
# 3. PCA 적용 — 전체 주성분 분석
# ════════════════════════════════════════════════════
pca_full = PCA()         # n_components 미지정 = 전체 주성분 계산
pca_full.fit(X_scaled)

print("\n" + "=" * 50)
print("각 주성분의 고유값(분산):")
print(pca_full.explained_variance_.round(4))

evr = pca_full.explained_variance_ratio_
print("설명된 분산 비율:", evr.round(4))
print("누적 설명 분산 비율:", np.cumsum(evr).round(4))

# 실행 결과 예시
# 각 주성분의 고유값: [2.9381 0.9202 0.1478 0.0208]
# 설명된 분산 비율: [0.7296 0.2285 0.0367 0.0052]
# 누적 설명 분산 비율: [0.7296 0.9581 0.9948 1.0000]


# ════════════════════════════════════════════════════
# 4. 2차원으로 차원 축소
# ════════════════════════════════════════════════════
pca_2d   = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)

print(f"\n원본 shape:  {X_scaled.shape}")   # (150, 4)
print(f"축소 후 shape: {X_pca_2d.shape}")  # (150, 2)
print(f"보존된 분산: {pca_2d.explained_variance_ratio_.sum():.2%}")


# ════════════════════════════════════════════════════
# 5. Scree Plot + 누적 EVR 시각화
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("PCA 주성분 개수 선택 가이드", fontsize=13, fontweight="bold")

n_comp  = len(pca_full.explained_variance_ratio_)
x_ticks = range(1, n_comp + 1)

# ── Scree Plot
ax1 = axes[0]
ax1.bar(x_ticks, pca_full.explained_variance_ratio_ * 100,
        color="steelblue", alpha=0.8, edgecolor="white")
ax1.plot(x_ticks, pca_full.explained_variance_ratio_ * 100,
         "ro-", markersize=6)
ax1.set_xlabel("주성분 번호")
ax1.set_ylabel("설명 분산 비율 (%)")
ax1.set_title("Scree Plot")
ax1.set_xticks(x_ticks)
ax1.grid(True, alpha=0.3)

# ── 누적 EVR
ax2     = axes[1]
cum_evr = np.cumsum(pca_full.explained_variance_ratio_) * 100
ax2.plot(x_ticks, cum_evr, "bs-", markersize=8, linewidth=2)
ax2.axhline(y=90, color="red",    linestyle="--", label="90% 기준선")
ax2.axhline(y=95, color="orange", linestyle="--", label="95% 기준선")
for i, v in enumerate(cum_evr):
    ax2.annotate(f"{v:.1f}%",
                 xy=(i + 1, v), xytext=(5, -15),
                 textcoords="offset points", fontsize=9)
ax2.set_xlabel("주성분 개수")
ax2.set_ylabel("누적 설명 분산 비율 (%)")
ax2.set_title("누적 Explained Variance Ratio")
ax2.set_xticks(x_ticks)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/scree_plot.png", dpi=150, bbox_inches="tight")
print("\n[저장] outputs/scree_plot.png")
plt.show()


# ════════════════════════════════════════════════════
# 6. 2D 산점도 + 로딩 플롯 (Biplot)
# ════════════════════════════════════════════════════
colors  = ["royalblue", "tomato", "forestgreen"]
markers = ["o", "s", "^"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ── PCA 2D 시각화
ax1 = axes[0]
for i, (cls, tname) in enumerate(zip(np.unique(y), target_names)):
    mask = y == cls
    ax1.scatter(X_pca_2d[mask, 0], X_pca_2d[mask, 1],
                c=colors[i], marker=markers[i],
                label=tname, alpha=0.8, s=60)
ax1.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]:.1%})")
ax1.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]:.1%})")
ax1.set_title("Iris 데이터 PCA 2D 투영")
ax1.legend()
ax1.grid(True, alpha=0.3)

# ── 로딩 플롯 (원본 특성과 주성분의 관계)
ax2      = axes[1]
loadings = pca_2d.components_.T   # (4 특성, 2 주성분)
for j, fname in enumerate(feature_names):
    ax2.arrow(0, 0, loadings[j, 0], loadings[j, 1],
              head_width=0.03, head_length=0.02,
              fc="crimson", ec="crimson")
    ax2.text(loadings[j, 0] * 1.15, loadings[j, 1] * 1.15,
             fname, fontsize=9, ha="center")
circle = plt.Circle((0, 0), 1, fill=False,
                    color="gray", linestyle="--", alpha=0.5)
ax2.add_patch(circle)
ax2.set_xlim(-1.3, 1.3)
ax2.set_ylim(-1.3, 1.3)
ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")
ax2.set_title("PCA 로딩 플롯 (Biplot)")
ax2.axhline(0, color="k", linewidth=0.5)
ax2.axvline(0, color="k", linewidth=0.5)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/pca_2d.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/pca_2d.png")
plt.show()


# ════════════════════════════════════════════════════
# 7. 3D 시각화 (3개 주성분)
# ════════════════════════════════════════════════════
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

pca_3d   = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_scaled)

fig = plt.figure(figsize=(9, 7))
ax  = fig.add_subplot(111, projection="3d")

for i, (cls, tname) in enumerate(zip(np.unique(y), target_names)):
    mask = y == cls
    ax.scatter(X_pca_3d[mask, 0], X_pca_3d[mask, 1], X_pca_3d[mask, 2],
               c=colors[i], marker=markers[i],
               label=tname, alpha=0.8, s=50)

cum3 = pca_3d.explained_variance_ratio_.cumsum()[-1]
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.set_title(f"Iris PCA 3D 투영 (누적 EVR: {cum3:.1%})")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/pca_3d.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/pca_3d.png")
plt.show()


# ════════════════════════════════════════════════════
# 8. 주성분 로딩 히트맵 (각 특성의 PC 기여도)
# ════════════════════════════════════════════════════
loadings_full = pd.DataFrame(
    pca_full.components_,
    columns=feature_names,
    index=[f"PC{i+1}" for i in range(len(feature_names))]
)

plt.figure(figsize=(8, 4))
sns.heatmap(loadings_full, annot=True, fmt=".3f",
            cmap="RdBu_r", center=0,
            linewidths=0.5, cbar_kws={"label": "로딩 값"})
plt.title("PCA 로딩 행렬 (특성 × 주성분)")
plt.tight_layout()
plt.savefig("outputs/pca_loadings_heatmap.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/pca_loadings_heatmap.png")
plt.show()

print("\n✅ 01_pca_basics.py 완료")
