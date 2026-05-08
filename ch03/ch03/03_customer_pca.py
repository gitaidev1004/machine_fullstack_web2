"""
ch03/03_customer_pca.py
실전 데이터셋 — 고객 데이터 차원 축소 분석
: 데이터 생성 → PCA 분석 → K-Means 군집화 → 이상치 탐지 → 모델 저장
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, classification_report

os.makedirs("outputs", exist_ok=True)
os.makedirs("models",  exist_ok=True)

np.random.seed(42)

# ════════════════════════════════════════════════════
# 1. 고객 데이터 시뮬레이션 (3개 세그먼트, 30개 특성)
# ════════════════════════════════════════════════════

def make_customer_segment(n: int, profile: dict) -> pd.DataFrame:
    """세그먼트 프로파일 기반 고객 데이터 생성"""
    data = {}

    # ── 구매 행동 (8개)
    data["total_amount"]   = np.random.normal(profile["amt"], profile["amt"] * 0.3, n)
    data["purchase_count"] = np.random.poisson(profile["cnt"], n).astype(float)
    data["avg_amount"]     = data["total_amount"] / (data["purchase_count"] + 1)
    data["recency_days"]   = np.random.exponential(profile["rec"], n)
    data["max_single"]     = data["avg_amount"] * np.random.uniform(1.5, 3.0, n)
    data["refund_count"]   = np.random.poisson(profile["refund"], n).astype(float)
    data["coupon_used"]    = np.random.poisson(profile["coupon"], n).astype(float)
    data["loyalty_points"] = data["total_amount"] * np.random.uniform(0.01, 0.05, n)

    # ── 카테고리 선호 (10개)
    cats = ["fashion", "electronics", "food", "beauty",
            "furniture", "sports", "books", "toys", "travel", "health"]
    for cat in cats:
        data[f"cat_{cat}"] = np.abs(np.random.normal(profile.get(f"cat_{cat}", 0), 1, n))

    # ── 행동 패턴 (7개)
    data["visit_count"]  = np.random.poisson(profile["visits"],   n).astype(float)
    data["avg_duration"] = np.random.normal(profile["duration"],  5, n)
    data["click_count"]  = np.random.poisson(profile["clicks"],   n).astype(float)
    data["cart_add"]     = np.random.poisson(profile["cart"],     n).astype(float)
    data["wishlist_add"] = np.random.poisson(profile["wish"],     n).astype(float)
    data["review_count"] = np.random.poisson(profile["reviews"],  n).astype(float)
    data["social_share"] = np.random.poisson(profile["social"],   n).astype(float)

    # ── 인구통계 (5개)
    data["age"]              = np.random.normal(profile["age"], 8, n)
    data["gender"]           = np.random.binomial(1, 0.5, n).astype(float)
    data["region_code"]      = np.random.randint(1, 18, n).astype(float)
    data["membership_grade"] = np.random.choice([1, 2, 3, 4], n,
                                                 p=profile["grade"]).astype(float)
    data["tenure_months"]    = np.random.exponential(profile["tenure"], n)

    return pd.DataFrame(data)


# ── 세그먼트별 프로파일
df_premium = make_customer_segment(500, {
    "amt": 500000, "cnt": 20, "rec": 15, "refund": 1, "coupon": 5,
    "visits": 30, "duration": 25, "clicks": 80, "cart": 15,
    "wish": 20, "reviews": 8, "social": 3,
    "age": 38, "grade": [0.05, 0.10, 0.35, 0.50], "tenure": 48,
})
df_regular = make_customer_segment(1000, {
    "amt": 150000, "cnt": 6, "rec": 45, "refund": 0.5, "coupon": 3,
    "visits": 10, "duration": 15, "clicks": 30, "cart": 6,
    "wish": 8, "reviews": 2, "social": 1,
    "age": 32, "grade": [0.20, 0.50, 0.25, 0.05], "tenure": 18,
})
df_inactive = make_customer_segment(500, {
    "amt": 20000, "cnt": 1, "rec": 200, "refund": 0.2, "coupon": 1,
    "visits": 2, "duration": 5, "clicks": 5, "cart": 1,
    "wish": 2, "reviews": 0.2, "social": 0.1,
    "age": 45, "grade": [0.60, 0.30, 0.08, 0.02], "tenure": 6,
})

df_premium["segment"]  = "Premium"
df_regular["segment"]  = "Regular"
df_inactive["segment"] = "Inactive"

df_all = pd.concat([df_premium, df_regular, df_inactive], ignore_index=True)
df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"총 고객 수: {len(df_all):,}명")
print(f"특성 수:   {df_all.shape[1] - 1}개")
print(df_all.groupby("segment").size())


# ════════════════════════════════════════════════════
# 2. 전처리 및 PCA 적용
# ════════════════════════════════════════════════════
feature_cols = [c for c in df_all.columns if c != "segment"]
X            = df_all[feature_cols].values
y_true       = df_all["segment"].values

# 음수 클리핑 (시뮬레이션 데이터 정제)
X = np.clip(X, 0, None)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 전체 주성분 분석
pca_full = PCA(random_state=42)
pca_full.fit(X_scaled)

cumevr = np.cumsum(pca_full.explained_variance_ratio_)
n_90   = int(np.argmax(cumevr >= 0.90)) + 1
n_95   = int(np.argmax(cumevr >= 0.95)) + 1
print(f"\n90% EVR 달성 주성분 수: {n_90}개")
print(f"95% EVR 달성 주성분 수: {n_95}개")

# 2D 시각화용 PCA
pca_2d   = PCA(n_components=2, random_state=42)
X_pca2   = pca_2d.fit_transform(X_scaled)


# ════════════════════════════════════════════════════
# 3. 2D 산점도 + 로딩 히트맵
# ════════════════════════════════════════════════════
seg_colors = {"Premium": "#1f77b4", "Regular": "#2ca02c", "Inactive": "#d62728"}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("고객 데이터 PCA 분석", fontsize=13, fontweight="bold")

# ── 2D 산점도
ax1 = axes[0]
for seg, color in seg_colors.items():
    mask = y_true == seg
    ax1.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
                c=color, label=seg, alpha=0.4, s=12)
ax1.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]:.1%})")
ax1.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]:.1%})")
ax1.set_title("PCA 2D 투영 (실제 세그먼트)")
ax1.legend(markerscale=3)
ax1.grid(True, alpha=0.3)

# ── 로딩 히트맵 (상위 10 특성, PC1~PC5)
pca_5       = PCA(n_components=5, random_state=42)
pca_5.fit(X_scaled)
loadings_df = pd.DataFrame(
    pca_5.components_.T,
    index=feature_cols,
    columns=[f"PC{i+1}" for i in range(5)]
)
top_feats = loadings_df.abs().max(axis=1).nlargest(10).index
ax2 = axes[1]
sns.heatmap(loadings_df.loc[top_feats],
            annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax2, cbar_kws={"label": "로딩 값"})
ax2.set_title("PC 로딩 히트맵 (상위 10 특성)")
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)

plt.tight_layout()
plt.savefig("outputs/customer_pca.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/customer_pca.png")
plt.show()


# ════════════════════════════════════════════════════
# 4. 최적 클러스터 수 탐색 (Elbow + Silhouette)
# ════════════════════════════════════════════════════
pca_10   = PCA(n_components=10, random_state=42)
X_pca10  = pca_10.fit_transform(X_scaled)

inertias   = []
sil_scores = []
k_range    = range(2, 9)

print("\n클러스터 수 탐색 중...")
for k in k_range:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_pca10)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca10, labels, sample_size=500))
    print(f"  k={k}: inertia={km.inertia_:.0f}, silhouette={sil_scores[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(k_range, inertias,   "bo-", markersize=7)
axes[0].set_xlabel("클러스터 수 (k)")
axes[0].set_ylabel("이너셔(Inertia)")
axes[0].set_title("Elbow Method")
axes[0].grid(True, alpha=0.3)

axes[1].plot(k_range, sil_scores, "rs-", markersize=7)
axes[1].set_xlabel("클러스터 수 (k)")
axes[1].set_ylabel("실루엣 점수")
axes[1].set_title("Silhouette Score")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/kmeans_selection.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/kmeans_selection.png")
plt.show()


# ════════════════════════════════════════════════════
# 5. K-Means k=3 군집화 및 프로파일 분석
# ════════════════════════════════════════════════════
km_final      = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = km_final.fit_predict(X_pca10)

sil = silhouette_score(X_pca10, cluster_labels)
print(f"\n최종 실루엣 점수 (k=3): {sil:.4f}")

unique, counts = np.unique(cluster_labels, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  클러스터 {u}: {c}명")

df_all["cluster"] = cluster_labels
profile_cols      = ["total_amount", "purchase_count", "recency_days",
                     "visit_count", "avg_duration"]
cluster_profile   = df_all.groupby("cluster")[profile_cols].mean().round(1)
print("\n클러스터별 특성 평균:")
print(cluster_profile.to_string())

# ── 클러스터 시각화
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cluster_colors = {0: "#ff7f0e", 1: "#9467bd", 2: "#8c564b"}

ax1 = axes[0]
for cl, color in cluster_colors.items():
    mask = cluster_labels == cl
    ax1.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
                c=color, label=f"Cluster {cl}", alpha=0.5, s=12)
ax1.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]:.1%})")
ax1.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]:.1%})")
ax1.set_title("K-Means 군집 결과 (PCA 2D)")
ax1.legend(markerscale=3)
ax1.grid(True, alpha=0.3)

ax2 = axes[1]
cluster_profile[["total_amount", "purchase_count",
                 "recency_days"]].plot(kind="bar", ax=ax2, rot=0)
ax2.set_title("클러스터별 주요 특성 평균")
ax2.set_xlabel("클러스터")
ax2.legend(loc="upper right")
ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("outputs/cluster_result.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/cluster_result.png")
plt.show()


# ════════════════════════════════════════════════════
# 6. 재구성 오류 기반 이상치 탐지
# ════════════════════════════════════════════════════
# 인위적 이상치 생성 (50명)
n_outliers      = 50
X_outliers      = np.random.uniform(X_scaled.min() * 3, X_scaled.max() * 3,
                                    (n_outliers, X_scaled.shape[1]))
X_with_outliers = np.vstack([X_scaled, X_outliers])
y_outlier       = np.array([0] * len(X_scaled) + [1] * n_outliers)

# PCA 재구성 오류 계산 (15개 주성분)
pca_recon  = PCA(n_components=15, random_state=42)
X_reduced  = pca_recon.fit_transform(X_with_outliers)
X_restored = pca_recon.inverse_transform(X_reduced)

recon_error = np.mean((X_with_outliers - X_restored) ** 2, axis=1)

# 임계값: 정상 데이터의 99th 백분위수
threshold         = np.percentile(recon_error[:len(X_scaled)], 99)
predicted_outliers = (recon_error > threshold).astype(int)

print(f"\n이상치 탐지 임계값: {threshold:.6f}")
print(f"탐지된 이상치 수: {predicted_outliers.sum()}개 (실제: {n_outliers}개)")
print("\n이상치 탐지 성능:")
print(classification_report(y_outlier, predicted_outliers,
                             target_names=["정상", "이상치"]))

# ── 재구성 오류 분포 시각화
plt.figure(figsize=(10, 4))
plt.hist(recon_error[:len(X_scaled)], bins=60, alpha=0.7,
         color="steelblue", label="정상 데이터", density=True)
plt.hist(recon_error[len(X_scaled):], bins=20, alpha=0.7,
         color="tomato", label="이상치", density=True)
plt.axvline(threshold, color="black", linestyle="--", linewidth=2,
            label=f"임계값 ({threshold:.4f})")
plt.xlabel("재구성 오류 (MSE)")
plt.ylabel("밀도")
plt.title("PCA 재구성 오류 분포 — 이상치 탐지")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/anomaly_detection.png", dpi=150, bbox_inches="tight")
print("[저장] outputs/anomaly_detection.png")
plt.show()


# ════════════════════════════════════════════════════
# 7. 모델 저장
# ════════════════════════════════════════════════════
# 서비스에서 사용할 모델들 저장
joblib.dump(pca_10,    "models/customer_pca.joblib",    compress=3)
joblib.dump(scaler,    "models/customer_scaler.joblib", compress=3)
joblib.dump(km_final,  "models/customer_kmeans.joblib", compress=3)
joblib.dump(threshold, "models/anomaly_threshold.joblib")

print("\n모델 저장 완료:")
for f in ["customer_pca.joblib", "customer_scaler.joblib",
          "customer_kmeans.joblib", "anomaly_threshold.joblib"]:
    size = os.path.getsize(f"models/{f}")
    print(f"  models/{f}  ({size:,} bytes)")

# 특성명 저장 (서비스에서 참조)
import json
with open("models/feature_names.json", "w", encoding="utf-8") as f:
    json.dump(feature_cols, f, ensure_ascii=False, indent=2)

print("\n✅ 03_customer_pca.py 완료")
