"""
ch03/customer_data_generator.py
고객 데이터 생성 공유 모듈 — 03_customer_pca.py 와 04_db_pipeline.py 에서 공통 사용
"""

import numpy as np
import pandas as pd

np.random.seed(42)


def make_customer_segment(n: int, profile: dict) -> pd.DataFrame:
    """세그먼트 프로파일 기반 고객 데이터 생성"""
    data = {}
    # 구매 행동 (8개)
    data["total_amount"]   = np.random.normal(profile["amt"], profile["amt"] * 0.3, n)
    data["purchase_count"] = np.random.poisson(profile["cnt"], n).astype(float)
    data["avg_amount"]     = data["total_amount"] / (data["purchase_count"] + 1)
    data["recency_days"]   = np.random.exponential(profile["rec"], n)
    data["max_single"]     = data["avg_amount"] * np.random.uniform(1.5, 3.0, n)
    data["refund_count"]   = np.random.poisson(profile["refund"],  n).astype(float)
    data["coupon_used"]    = np.random.poisson(profile["coupon"],  n).astype(float)
    data["loyalty_points"] = data["total_amount"] * np.random.uniform(0.01, 0.05, n)

    # 카테고리 선호 (10개)
    for cat in ["fashion", "electronics", "food", "beauty", "furniture",
                "sports", "books", "toys", "travel", "health"]:
        data[f"cat_{cat}"] = np.abs(np.random.normal(0, 1, n))

    # 행동 패턴 (7개)
    data["visit_count"]  = np.random.poisson(profile["visits"],   n).astype(float)
    data["avg_duration"] = np.random.normal(profile["duration"],  5, n)
    data["click_count"]  = np.random.poisson(profile["clicks"],   n).astype(float)
    data["cart_add"]     = np.random.poisson(profile["cart"],     n).astype(float)
    data["wishlist_add"] = np.random.poisson(profile["wish"],     n).astype(float)
    data["review_count"] = np.random.poisson(profile["reviews"],  n).astype(float)
    data["social_share"] = np.random.poisson(profile["social"],   n).astype(float)

    # 인구통계 (5개)
    data["age"]              = np.random.normal(profile["age"], 8, n)
    data["gender"]           = np.random.binomial(1, 0.5, n).astype(float)
    data["region_code"]      = np.random.randint(1, 18, n).astype(float)
    data["membership_grade"] = np.random.choice([1, 2, 3, 4], n,
                                                 p=profile["grade"]).astype(float)
    data["tenure_months"]    = np.random.exponential(profile["tenure"], n)
    return pd.DataFrame(data)


def generate_all_customers() -> pd.DataFrame:
    """전체 고객 데이터(프리미엄+일반+비활성) 생성 및 반환"""
    df_p = make_customer_segment(500, {
        "amt": 500000, "cnt": 20, "rec": 15, "refund": 1, "coupon": 5,
        "visits": 30, "duration": 25, "clicks": 80, "cart": 15,
        "wish": 20, "reviews": 8, "social": 3,
        "age": 38, "grade": [0.05, 0.10, 0.35, 0.50], "tenure": 48,
    })
    df_r = make_customer_segment(1000, {
        "amt": 150000, "cnt": 6, "rec": 45, "refund": 0.5, "coupon": 3,
        "visits": 10, "duration": 15, "clicks": 30, "cart": 6,
        "wish": 8, "reviews": 2, "social": 1,
        "age": 32, "grade": [0.20, 0.50, 0.25, 0.05], "tenure": 18,
    })
    df_i = make_customer_segment(500, {
        "amt": 20000, "cnt": 1, "rec": 200, "refund": 0.2, "coupon": 1,
        "visits": 2, "duration": 5, "clicks": 5, "cart": 1,
        "wish": 2, "reviews": 0.2, "social": 0.1,
        "age": 45, "grade": [0.60, 0.30, 0.08, 0.02], "tenure": 6,
    })
    df_p["segment"] = "Premium"
    df_r["segment"] = "Regular"
    df_i["segment"] = "Inactive"

    df_all = pd.concat([df_p, df_r, df_i], ignore_index=True)
    df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)
    df_all = df_all.clip(lower=0)
    return df_all
