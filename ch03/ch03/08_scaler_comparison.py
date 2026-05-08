"""
ch03/08_scaler_comparison.py
연습문제 2번 풀이 — StandardScaler vs MinMaxScaler PCA 결과 비교
: 두 스케일러 적용 후 PCA EVR, 주성분 구조, 이상치 민감도 비교
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.datasets import load_iris, fetch_california_housing
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler

os.makedirs("outputs", exist_ok=True)
np.random.seed(42)


def run_pca_with_scaler(X: np.ndarray, scaler, n_components: int = 2,
                        label: str = ""):
    """스케일러 적용 후 PCA 수행, 결과 반환"""
    X_scaled = scaler.fit_transform(X)
    pca      = PCA(n_components=n_components, random_state=42)
    X_pca    = pca.fit_transform(X_scaled)
    return {
        "X_scaled":  X_scaled,
        "X_pca":     X_pca,
        "pca":       pca,
        "evr":       pca.explained_variance_ratio_,
        "label":     label,
    }


# ════════════════════════════════════════════════════
# 1. Iris 데이터셋으로 기초 비교
# ════════════════════════════════════════════════════
iris = load_iris()
X    = iris.data
y    = iris.target
target_names = iris.target_names
colors  = ["royalblue", "tomato", "forestgreen"]
markers = ["o", "s", "^"]

# ── 스케일러별 PCA
res_std     = run_pca_with_scaler(X, StandardScaler(), label="StandardScaler")
res_minmax  = run_pca_with_scaler(X, MinMaxScaler(),   label="MinMaxScaler")
res_noscale = run_pca_with_scaler(X, lambda x: x,     label="스케일링 없음")

# 스케일링 없음 처리 (람다 스케일러)
class IdentityScaler:
    def fit_transform(self, X):
        return np.array(X)
res_noscale = run_pca_with_scaler(X, IdentityScaler(), label="스케일링 없음")

print("Iris 데이터셋 — 스케일러별 PCA 결과")
print("-" * 55)
for res in [res_std, res_minmax, res_noscale]:
    evr = res["evr"]
    print(f"  {res['label']:18s} | EVR: PC1={evr[0]:.4f}, PC2={evr[1]:.4f}, "
          f"합={evr.sum():.4f}")

# ── 2D 시각화 비교
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("스케일러별 PCA 2D 투영 비교 (Iris)", fontsize=12, fontweight="bold")

for ax, res in zip(axes, [res_std, res_minmax, res_noscale]):
    for i, (cls, tname) in enumerate(zip(np.unique(y), target_names)):
        mask = y == cls
        ax.scatter(res["X_pca"][mask, 0], res["X_pca"][mask, 1],
                   c=colors[i], marker=markers[i],
                   label=tname, alpha=0.8, s=50)
    evr = res["evr"]
    ax.set_xlabel(f"PC1 ({evr[0]:.1%})")
    ax.set_ylabel(f"PC2 ({evr[1]:.1%})")
    ax.set_title(f"{res['label']}\n(총 EVR: {evr.sum():.2%})")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/scaler_comparison_iris.png", dpi=150, bbox_inches="tight")
print("\n[저장] outputs/scaler_comparison_iris.png")
plt.show()


# ════════════════════════════════════════════════════
# 2. 이상치 민감도 실험
# ════════════════════════════════════════════════════
print("\n\n이상치 민감도 실험")
print("-" * 55)

# Iris 데이터에 극단 이상치 1개 추가
X_with_outlier = np.vstack([X, [[100, 100, 100, 100]]])  # 극단 이상치
y_with_outlier = np.append(y, [3])

for scaler_name, scaler_obj in [("StandardScaler", StandardScaler()),
                                  ("MinMaxScaler",   MinMaxScaler())]:
    pca_full     = PCA(n_components=2, random_state=42)
    X_s_clean    = scaler_obj.fit_transform(X)
    X_s_outlier  = scaler_obj.fit_transform(X_with_outlier)
    X_pca_clean  = pca_full.fit_transform(X_s_clean)

    pca_out      = PCA(n_components=2, random_state=42)
    X_pca_out    = pca_out.fit_transform(X_s_outlier)

    evr_clean = pca_full.explained_variance_ratio_.sum()
    evr_out   = pca_out.explained_variance_ratio_.sum()
    print(f"  {scaler_name:18s} | 정상 EVR: {evr_clean:.4f} | "
          f"이상치 포함 EVR: {evr_out:.4f} | "
          f"변화: {evr_out - evr_clean:+.4f}")

print("\n→ MinMaxScaler는 이상치에 더 취약 (전체 범위가 0~1로 압축되어 정상 데이터 분산 감소)")
print("→ StandardScaler는 이상치에 상대적으로 강건 (표준편차 단위이므로 영향 분산)")


# ════════════════════════════════════════════════════
# 3. 스케일러 특성 및 적합 상황 요약
# ════════════════════════════════════════════════════
print("\n\n스케일러 선택 가이드")
print("=" * 65)
rows = [
    ("항목",              "StandardScaler",                "MinMaxScaler"),
    ("변환 공식",         "(x - μ) / σ",                  "(x - min) / (max - min)"),
    ("출력 범위",         "평균 0, 표준편차 1",           "0 ~ 1 (또는 지정 범위)"),
    ("이상치 영향",       "낮음 (분산 기반)",              "높음 (최솟값/최댓값 기반)"),
    ("PCA 적합성",        "★★★★★ 강력 권장",             "★★★ 조건부 권장"),
    ("권장 상황",         "이상치 있을 때, 정규분포 데이터", "범위가 명확한 경우 (이미지 픽셀 등)"),
]
col_w = [20, 30, 30]
for row in rows:
    print("  ".join(str(v).ljust(col_w[i]) for i, v in enumerate(row)))

print("\n결론: PCA에는 StandardScaler가 권장됩니다.")
print("  이유 1: 이상치가 전체 스케일 변환을 왜곡하지 않음")
print("  이유 2: 분산 기반이므로 PCA의 '분산 최대화' 목적에 정합")
print("  이유 3: 특성의 분포가 정규분포에 가까워져 PCA 가정에 부합")

print("\n✅ 08_scaler_comparison.py 완료")
