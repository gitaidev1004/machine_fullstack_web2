"""
app/services/pca_service.py
PCA 모델 서비스 레이어 — 모델 로드, 변환, 클러스터 분류, 이상치 탐지
"""

import joblib
import numpy as np
from pathlib import Path
from functools import lru_cache

MODEL_DIR = Path("models")

# 클러스터 번호 → 이름 매핑 (03_customer_pca.py 실행 결과에 따라 조정)
CLUSTER_NAMES = {
    0: "프리미엄 고객 (VIP)",
    1: "일반 활성 고객",
    2: "비활성 / 이탈 위험 고객",
}

# 서비스 입력 특성 순서 (CustomerInput 필드와 동일)
SERVICE_FEATURES = [
    "total_amount", "purchase_count", "avg_amount",
    "recency_days", "max_single", "visit_count",
    "avg_duration", "click_count", "cart_add",
    "review_count", "age", "tenure_months",
]


@lru_cache(maxsize=1)
def load_models():
    """PCA, Scaler, KMeans, 임계값 — 싱글턴 패턴으로 앱 기동 시 1회 로드"""
    pca       = joblib.load(MODEL_DIR / "customer_pca.joblib")
    scaler    = joblib.load(MODEL_DIR / "customer_scaler.joblib")
    kmeans    = joblib.load(MODEL_DIR / "customer_kmeans.joblib")
    threshold = joblib.load(MODEL_DIR / "anomaly_threshold.joblib")
    return pca, scaler, kmeans, float(threshold)


def _pad_features(features_s: np.ndarray, target_n: int) -> np.ndarray:
    """
    스케일러가 학습한 특성 수와 입력 특성 수가 다를 때
    부족한 만큼 0으로 패딩 (카테고리 특성 등 누락분)
    """
    current_n = features_s.shape[1]
    if current_n < target_n:
        pad = np.zeros((features_s.shape[0], target_n - current_n))
        features_s = np.hstack([features_s, pad])
    elif current_n > target_n:
        features_s = features_s[:, :target_n]
    return features_s


def transform_customer(input_dict: dict) -> dict:
    """
    고객 데이터 PCA 변환 및 클러스터 분류
    - input_dict: CustomerInput.dict() 결과
    """
    pca, scaler, kmeans, threshold = load_models()

    # 특성 배열 구성 (SERVICE_FEATURES 순서)
    raw = np.array([[input_dict.get(f, 0.0) for f in SERVICE_FEATURES]])

    # 스케일러 입력 차원에 맞게 패딩 후 표준화
    raw_padded  = _pad_features(raw, scaler.n_features_in_)
    features_s  = scaler.transform(raw_padded)

    # PCA 변환
    pc_values = pca.transform(features_s)[0]

    # 재구성 오류 계산 (이상치 점수)
    restored      = pca.inverse_transform(pc_values.reshape(1, -1))
    anomaly_score = float(np.mean((features_s - restored) ** 2))

    # K-Means 클러스터 분류
    cluster = int(kmeans.predict(pc_values.reshape(1, -1))[0])

    # PC1 특성 기여도 (로딩 절댓값)
    loadings     = pca.components_[0]                          # PC1 로딩 벡터
    n_contrib    = min(len(SERVICE_FEATURES), len(loadings))
    feature_contrib = {
        SERVICE_FEATURES[i]: round(float(abs(loadings[i])), 4)
        for i in range(n_contrib)
    }

    return {
        "pc_values":       pc_values.tolist(),
        "cluster_label":   cluster,
        "cluster_name":    CLUSTER_NAMES.get(cluster, f"클러스터 {cluster}"),
        "anomaly_score":   round(anomaly_score, 8),
        "is_anomaly":      anomaly_score > threshold,
        "explained_var":   round(float(pca.explained_variance_ratio_.sum()), 4),
        "feature_contrib": feature_contrib,
    }


def get_model_info() -> dict:
    """로드된 모델의 메타 정보 반환"""
    pca, scaler, kmeans, threshold = load_models()
    return {
        "n_features_in":    int(pca.n_features_in_),
        "n_components":     int(pca.n_components_),
        "explained_var":    round(float(pca.explained_variance_ratio_.sum()), 4),
        "evr_per_component": [round(float(v), 4)
                              for v in pca.explained_variance_ratio_],
        "n_clusters":       int(kmeans.n_clusters),
        "anomaly_threshold": round(threshold, 8),
    }
