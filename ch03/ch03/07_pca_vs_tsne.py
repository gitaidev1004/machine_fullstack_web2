"""
ch03/07_pca_vs_tsne.py
연습문제 3번 풀이 — PCA vs t-SNE 시각화 비교
: Iris 데이터셋에서 두 기법의 2D 시각화 결과 비교
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import os
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

os.makedirs("outputs", exist_ok=True)
np.random.seed(42)

# ════════════════════════════════════════════════════
# 1. 데이터 준비
# ════════════════════════════════════════════════════
iris          = load_iris()
X             = iris.data
y             = iris.target
feature_names = iris.feature_names
target_names  = iris.target_names

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

colors  = ["royalblue", "tomato", "forestgreen"]
markers = ["o", "s", "^"]

# ════════════════════════════════════════════════════
# 2. PCA 2D
# ════════════════════════════════════════════════════
t0     = time.time()
pca    = PCA(n_components=2, random_state=42)
X_pca  = pca.fit_transform(X_scaled)
t_pca  = time.time() - t0
evr    = pca.explained_variance_ratio_
print(f"PCA   — 시간: {t_pca:.4f}초 | EVR: {evr[0]:.3f} + {evr[1]:.3f} = {evr.sum():.3f}")

# ════════════════════════════════════════════════════
# 3. t-SNE 2D (다양한 perplexity)
# ════════════════════════════════════════════════════
perplexities = [5, 30, 50]
tsne_results = {}
for perp in perplexities:
    t0   = time.time()
    tsne = TSNE(n_components=2, perplexity=perp,
                max_iter=1000, random_state=42)
    X_t  = tsne.fit_transform(X_scaled)
    t_t  = time.time() - t0
    tsne_results[perp] = {"X": X_t, "time": t_t}
    print(f"t-SNE (perp={perp:2d}) — 시간: {t_t:.4f}초 | KL divergence: {tsne.kl_divergence_:.4f}")


# ════════════════════════════════════════════════════
# 4. 비교 시각화
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
fig.suptitle("PCA vs t-SNE 2D 시각화 비교 (Iris 데이터셋)",
             fontsize=12, fontweight="bold")

# ── PCA 결과
ax = axes[0]
for i, (cls, tname) in enumerate(zip(np.unique(y), target_names)):
    mask = y == cls
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
               c=colors[i], marker=markers[i],
               label=tname, alpha=0.8, s=50)
ax.set_xlabel(f"PC1 ({evr[0]:.1%})")
ax.set_ylabel(f"PC2 ({evr[1]:.1%})")
ax.set_title(f"PCA\n(시간: {t_pca:.3f}s, EVR: {evr.sum():.2%})")
ax.legend(fontsize=7)
ax.grid(True, alpha=0.3)

# ── t-SNE 결과들
for j, perp in enumerate(perplexities):
    ax      = axes[j + 1]
    X_t     = tsne_results[perp]["X"]
    t_t     = tsne_results[perp]["time"]
    for i, (cls, tname) in enumerate(zip(np.unique(y), target_names)):
        mask = y == cls
        ax.scatter(X_t[mask, 0], X_t[mask, 1],
                   c=colors[i], marker=markers[i],
                   label=tname, alpha=0.8, s=50)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.set_title(f"t-SNE (perp={perp})\n(시간: {t_t:.3f}s)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/pca_vs_tsne.png", dpi=150, bbox_inches="tight")
print("\n[저장] outputs/pca_vs_tsne.png")
plt.show()


# ════════════════════════════════════════════════════
# 5. 주요 차이점 요약 출력
# ════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PCA vs t-SNE 비교 요약")
print("=" * 60)
summary = [
    ("항목",              "PCA",                   "t-SNE"),
    ("방법",              "선형 변환",             "비선형 확률 임베딩"),
    ("목적",              "분산 최대 보존",        "국소 구조 보존"),
    ("계산 시간",         "매우 빠름 (O(nd²))",    "느림 (O(n²))"),
    ("재현성",            "결정론적",              "확률적 (random_state 필요)"),
    ("새 데이터 변환",    "가능 (transform())",    "불가 (재학습 필요)"),
    ("하이퍼파라미터",    "n_components",          "perplexity, n_iter"),
    ("해석 가능성",       "주성분 로딩 분석 가능", "해석 어려움"),
    ("권장 사용처",       "전처리, 특성 추출, EVR 분석", "시각화 탐색"),
]
col_w = [20, 28, 28]
for row in summary:
    print("  ".join(str(v).ljust(col_w[i]) for i, v in enumerate(row)))

print("\n✅ 07_pca_vs_tsne.py 완료")
