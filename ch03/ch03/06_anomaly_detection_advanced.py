"""
ch03/06_anomaly_detection_advanced.py
PCA 기반 이상치 탐지 심화 실습
: 임계값별 Precision/Recall 분석, 주성분 수 영향 비교, 시각화
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, precision_recall_curve,
    roc_auc_score, roc_curve, average_precision_score
)

os.makedirs("outputs", exist_ok=True)
np.random.seed(42)


# ════════════════════════════════════════════════════
# 1. 데이터 생성 (정상 + 이상치)
# ════════════════════════════════════════════════════
N_NORMAL   = 2000
N_OUTLIERS = 100
N_FEATURES = 30

# 정상 데이터: 다변량 정규분포 3개 그룹
X_group1 = np.random.multivariate_normal(
    mean=np.zeros(N_FEATURES),
    cov=np.eye(N_FEATURES),
    size=int(N_NORMAL * 0.5)
)
X_group2 = np.random.multivariate_normal(
    mean=np.ones(N_FEATURES) * 2,
    cov=np.eye(N_FEATURES) * 0.5,
    size=int(N_NORMAL * 0.3)
)
X_group3 = np.random.multivariate_normal(
    mean=np.ones(N_FEATURES) * -1.5,
    cov=np.eye(N_FEATURES) * 0.8,
    size=int(N_NORMAL * 0.2)
)
X_normal = np.vstack([X_group1, X_group2, X_group3])

# 이상치: 균등분포 (정상 범위 훨씬 벗어남)
X_outliers = np.random.uniform(-8, 8, (N_OUTLIERS, N_FEATURES))

# 합치기
X_all    = np.vstack([X_normal, X_outliers])
y_true   = np.array([0] * len(X_normal) + [1] * N_OUTLIERS)   # 0=정상, 1=이상치

print(f"전체 데이터: {len(X_all)}건  (정상: {len(X_normal)}, 이상치: {N_OUTLIERS})")

# 표준화
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_all)


# ════════════════════════════════════════════════════
# 2. 주성분 수(n_components)별 탐지 성능 비교
# ════════════════════════════════════════════════════
n_comp_list = [2, 5, 10, 15, 20, 25]
results     = {}

print("\n주성분 수별 이상치 탐지 성능:")
print("-" * 60)

for n_comp in n_comp_list:
    pca       = PCA(n_components=n_comp, random_state=42)
    X_reduced = pca.fit_transform(X_scaled)
    X_restored = pca.inverse_transform(X_reduced)

    # 재구성 오류 계산
    recon_error = np.mean((X_scaled - X_restored) ** 2, axis=1)

    # 99th 백분위수를 임계값으로
    threshold = np.percentile(recon_error[y_true == 0], 99)
    y_pred    = (recon_error > threshold).astype(int)

    # 성능 지표
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)
    auc       = roc_auc_score(y_true, recon_error)
    evr       = pca.explained_variance_ratio_.sum()

    results[n_comp] = {
        "precision": precision, "recall": recall,
        "f1": f1, "auc": auc, "evr": evr,
        "threshold": threshold, "recon_error": recon_error
    }
    print(f"  PC={n_comp:2d} | EVR={evr:.2%} | "
          f"Precision={precision:.3f} | Recall={recall:.3f} | "
          f"F1={f1:.3f} | AUC={auc:.4f}")


# ════════════════════════════════════════════════════
# 3. 성능 비교 시각화
# ════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("PCA 주성분 수별 이상치 탐지 성능 비교", fontsize=13, fontweight="bold")

n_comps     = list(results.keys())
precisions  = [results[n]["precision"] for n in n_comps]
recalls     = [results[n]["recall"]    for n in n_comps]
f1s         = [results[n]["f1"]        for n in n_comps]
aucs        = [results[n]["auc"]       for n in n_comps]
evrs        = [results[n]["evr"] * 100 for n in n_comps]

# ── Precision / Recall / F1
ax1 = axes[0, 0]
ax1.plot(n_comps, precisions, "bo-", label="Precision", markersize=7)
ax1.plot(n_comps, recalls,    "rs-", label="Recall",    markersize=7)
ax1.plot(n_comps, f1s,        "g^-", label="F1 Score",  markersize=7)
ax1.set_xlabel("주성분 수 (n_components)")
ax1.set_ylabel("점수")
ax1.set_title("Precision / Recall / F1")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0, 1.05)

# ── AUC-ROC
ax2 = axes[0, 1]
ax2.plot(n_comps, aucs, "mp-", markersize=8, linewidth=2)
ax2.set_xlabel("주성분 수 (n_components)")
ax2.set_ylabel("AUC-ROC")
ax2.set_title("ROC AUC vs 주성분 수")
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0.5, 1.05)
for x, y in zip(n_comps, aucs):
    ax2.annotate(f"{y:.3f}", xy=(x, y), xytext=(0, 8),
                 textcoords="offset points", ha="center", fontsize=9)

# ── ROC 커브 비교 (3가지 n_comp)
ax3 = axes[1, 0]
highlight = [2, 10, 25]
for n_comp in highlight:
    re  = results[n_comp]["recon_error"]
    fpr, tpr, _ = roc_curve(y_true, re)
    auc_val      = results[n_comp]["auc"]
    ax3.plot(fpr, tpr, label=f"PC={n_comp} (AUC={auc_val:.3f})", linewidth=2)
ax3.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
ax3.set_xlabel("False Positive Rate")
ax3.set_ylabel("True Positive Rate")
ax3.set_title("ROC 커브 비교")
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

# ── EVR vs F1 산점도
ax4 = axes[1, 1]
scatter = ax4.scatter(evrs, f1s, c=aucs, cmap="RdYlGn",
                      s=120, edgecolors="gray", vmin=0.7, vmax=1.0)
for n_comp, evr, f1 in zip(n_comps, evrs, f1s):
    ax4.annotate(f"PC={n_comp}", xy=(evr, f1),
                 xytext=(5, 3), textcoords="offset points", fontsize=8)
plt.colorbar(scatter, ax=ax4, label="AUC-ROC")
ax4.set_xlabel("설명 분산 비율 EVR (%)")
ax4.set_ylabel("F1 Score")
ax4.set_title("EVR vs F1 (색상: AUC)")
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/anomaly_performance.png", dpi=150, bbox_inches="tight")
print("\n[저장] outputs/anomaly_performance.png")
plt.show()


# ════════════════════════════════════════════════════
# 4. 최적 주성분 수에서 재구성 오류 분포 시각화
# ════════════════════════════════════════════════════
best_n    = max(results, key=lambda n: results[n]["f1"])
best_res  = results[best_n]
best_re   = best_res["recon_error"]
best_thr  = best_res["threshold"]

print(f"\n최적 n_components: {best_n}  (F1={best_res['f1']:.4f}, AUC={best_res['auc']:.4f})")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f"최적 PCA (n_components={best_n}) 재구성 오류 분포", fontsize=12)

# ── 히스토그램
ax1 = axes[0]
ax1.hist(best_re[y_true == 0], bins=60, alpha=0.7, color="steelblue",
         label=f"정상 ({(y_true==0).sum()}건)", density=True)
ax1.hist(best_re[y_true == 1], bins=20, alpha=0.7, color="tomato",
         label=f"이상치 ({(y_true==1).sum()}건)", density=True)
ax1.axvline(best_thr, color="black", linestyle="--", linewidth=2,
            label=f"임계값 ({best_thr:.4f})")
ax1.set_xlabel("재구성 오류 (MSE)")
ax1.set_ylabel("밀도")
ax1.set_title("재구성 오류 분포")
ax1.legend()
ax1.grid(True, alpha=0.3)

# ── Precision-Recall 커브
ax2 = axes[1]
prc, rec, thr = precision_recall_curve(y_true, best_re)
ap            = average_precision_score(y_true, best_re)
ax2.plot(rec, prc, "b-", linewidth=2, label=f"PCA PC={best_n} (AP={ap:.3f})")
ax2.fill_between(rec, prc, alpha=0.1)
ax2.axhline(y=N_OUTLIERS / len(X_all), color="gray",
            linestyle="--", label="무작위 분류기 기준선")
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.set_title("Precision-Recall 커브")
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig("outputs/anomaly_pr_curve.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/anomaly_pr_curve.png")
plt.show()


# ════════════════════════════════════════════════════
# 5. 2D PCA 공간에서 이상치 시각화
# ════════════════════════════════════════════════════
pca_vis    = PCA(n_components=2, random_state=42)
X_pca2     = pca_vis.fit_transform(X_scaled)
recon_err2 = results[best_n]["recon_error"]

plt.figure(figsize=(10, 6))
sc = plt.scatter(X_pca2[y_true == 0, 0], X_pca2[y_true == 0, 1],
                 c=recon_err2[y_true == 0], cmap="Blues",
                 alpha=0.5, s=15, label="정상")
plt.scatter(X_pca2[y_true == 1, 0], X_pca2[y_true == 1, 1],
            c="red", marker="x", s=60, linewidths=1.5,
            label=f"이상치 (n={N_OUTLIERS})")
plt.colorbar(sc, label="재구성 오류 (정상 데이터)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title(f"PCA 2D 공간에서 이상치 분포 (최적 PC={best_n})")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/anomaly_2d_scatter.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/anomaly_2d_scatter.png")
plt.show()

print("\n✅ 06_anomaly_detection_advanced.py 완료")
