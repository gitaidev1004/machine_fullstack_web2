"""
ch03/05_incremental_pca_demo.py
IncrementalPCA — 대용량 데이터 메모리 효율 처리 시연
: 일반 PCA vs IncrementalPCA vs RandomizedSVD PCA 비교
"""

import numpy as np
import time
import tracemalloc
import matplotlib.pyplot as plt
import os
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification

os.makedirs("outputs", exist_ok=True)

np.random.seed(42)

# ════════════════════════════════════════════════════
# 1. 대용량 합성 데이터 생성
# ════════════════════════════════════════════════════
print("대용량 데이터 생성 중 (5000 샘플 × 100 특성)...")
X_large, y_large = make_classification(
    n_samples=5000,
    n_features=100,
    n_informative=30,
    n_redundant=40,
    random_state=42,
)
scaler  = StandardScaler()
X_large = scaler.fit_transform(X_large)
print(f"데이터 shape: {X_large.shape}")
print(f"메모리 크기: {X_large.nbytes / 1024:.1f} KB\n")

N_COMP     = 15
BATCH_SIZE = 500

# ════════════════════════════════════════════════════
# 2. 일반 PCA
# ════════════════════════════════════════════════════
print("=" * 55)
print("[일반 PCA]")
tracemalloc.start()
t0 = time.time()

pca_normal = PCA(n_components=N_COMP, random_state=42)
X_normal   = pca_normal.fit_transform(X_large)

elapsed_normal = time.time() - t0
mem_normal, _  = tracemalloc.get_traced_memory()
tracemalloc.stop()

evr_normal = pca_normal.explained_variance_ratio_.sum()
print(f"  학습 시간: {elapsed_normal:.4f}초")
print(f"  메모리 사용: {mem_normal / 1024:.1f} KB")
print(f"  총 EVR:   {evr_normal:.4f}  ({evr_normal:.2%})")
print(f"  출력 shape: {X_normal.shape}")


# ════════════════════════════════════════════════════
# 3. IncrementalPCA (배치 학습)
# ════════════════════════════════════════════════════
print("\n[IncrementalPCA]  batch_size =", BATCH_SIZE)
tracemalloc.start()
t0 = time.time()

ipca = IncrementalPCA(n_components=N_COMP, batch_size=BATCH_SIZE)
ipca.fit(X_large)                         # 배치 단위 partial_fit 자동 처리
X_incr = ipca.transform(X_large)

elapsed_incr = time.time() - t0
mem_incr, _  = tracemalloc.get_traced_memory()
tracemalloc.stop()

evr_incr = ipca.explained_variance_ratio_.sum()
print(f"  학습 시간: {elapsed_incr:.4f}초")
print(f"  메모리 사용: {mem_incr / 1024:.1f} KB")
print(f"  총 EVR:   {evr_incr:.4f}  ({evr_incr:.2%})")
print(f"  출력 shape: {X_incr.shape}")


# ════════════════════════════════════════════════════
# 4. RandomizedSVD PCA (빠른 근사)
# ════════════════════════════════════════════════════
print("\n[RandomizedSVD PCA]  svd_solver='randomized'")
tracemalloc.start()
t0 = time.time()

pca_rand = PCA(n_components=N_COMP, svd_solver="randomized",
               n_iter=4, random_state=42)
X_rand   = pca_rand.fit_transform(X_large)

elapsed_rand = time.time() - t0
mem_rand, _  = tracemalloc.get_traced_memory()
tracemalloc.stop()

evr_rand = pca_rand.explained_variance_ratio_.sum()
print(f"  학습 시간: {elapsed_rand:.4f}초")
print(f"  메모리 사용: {mem_rand / 1024:.1f} KB")
print(f"  총 EVR:   {evr_rand:.4f}  ({evr_rand:.2%})")
print(f"  출력 shape: {X_rand.shape}")


# ════════════════════════════════════════════════════
# 5. 결과 비교 시각화
# ════════════════════════════════════════════════════
methods = ["일반 PCA", "IncrementalPCA", "RandomizedSVD PCA"]
times   = [elapsed_normal, elapsed_incr, elapsed_rand]
mems    = [mem_normal / 1024, mem_incr / 1024, mem_rand / 1024]
evrs    = [evr_normal * 100, evr_incr * 100, evr_rand * 100]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("PCA 방법별 비교 (5000 × 100 데이터, 15 주성분)",
             fontsize=12, fontweight="bold")
colors = ["#0d6efd", "#198754", "#fd7e14"]

for ax, values, title, unit in zip(
    axes,
    [times, mems, evrs],
    ["학습 시간", "메모리 사용", "설명 분산 비율"],
    ["초", "KB", "%"]
):
    bars = ax.bar(methods, values, color=colors, alpha=0.8, edgecolor="white")
    ax.set_title(title)
    ax.set_ylabel(unit)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{v:.3f}{unit}", ha="center", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_xticklabels(methods, fontsize=8)

plt.tight_layout()
plt.savefig("outputs/pca_methods_comparison.png", dpi=150, bbox_inches="tight")
print("\n[저장] outputs/pca_methods_comparison.png")
plt.show()


# ════════════════════════════════════════════════════
# 6. EVR 수렴 비교 (IncrementalPCA 배치별 EVR 변화)
# ════════════════════════════════════════════════════
print("\n\nIncrementalPCA 배치별 EVR 수렴 관찰...")
evr_history = []
ipca_demo   = IncrementalPCA(n_components=N_COMP)
n_samples   = X_large.shape[0]

for start in range(0, n_samples, BATCH_SIZE):
    batch = X_large[start: start + BATCH_SIZE]
    if len(batch) < N_COMP:         # 배치가 주성분 수보다 작으면 스킵
        break
    ipca_demo.partial_fit(batch)
    evr_history.append(ipca_demo.explained_variance_ratio_.sum())

plt.figure(figsize=(8, 4))
plt.plot(range(1, len(evr_history) + 1), evr_history,
         "bs-", markersize=6, linewidth=2)
plt.axhline(y=evr_normal, color="red", linestyle="--",
            label=f"일반 PCA EVR ({evr_normal:.4f})")
plt.xlabel("처리된 배치 수")
plt.ylabel("누적 EVR")
plt.title("IncrementalPCA 배치 학습에 따른 EVR 수렴")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/incremental_pca_convergence.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/incremental_pca_convergence.png")
plt.show()

print("\n✅ 05_incremental_pca_demo.py 완료")
