# ============================================================
# ML 서비스: app/services/ml_service.py
# ============================================================
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

CACHE = {}

SEGMENT_INFO = {
    "HOT":     ("매우 높은 구매 가능성 (≥70%). 즉시 개인화 오퍼 발송.",
                "지금 바로 구매 전환 캠페인: 15% 할인 쿠폰 즉시 발송."),
    "WARM":    ("중간 구매 가능성 (40~70%). 추가 넛지(Nudge) 필요.",
                "리타겟팅 광고 + 장바구니 상품 재안내 이메일 발송."),
    "COLD":    ("낮은 구매 가능성 (20~40%). 재참여 캠페인 적합.",
                "재참여 이메일: 신상품 소개 + 포인트 리마인더 발송."),
    "DORMANT": ("매우 낮은 구매 가능성 (<20%). 비용 효율적 접근 필요.",
                "WIN-BACK 캠페인: 특별 혜택으로 재활성화 시도."),
}


def load_model(version: str = "v1.0"):
    if version not in CACHE:
        p = Path(f"models/purchase_lgb_{version}.joblib")
        if not p.exists():
            raise FileNotFoundError(
                f"모델 없음: {p}\n"
                "section_6_4/03_db_pipeline.py 를 먼저 실행하세요."
            )
        CACHE[version] = joblib.load(p)
    return CACHE[version]


def predict_purchase(inp: dict, version: str = "v1.0") -> dict:
    art       = load_model(version)
    model     = art["model"]
    feat_cols = art["feat_cols"]
    le_dict   = art["le_dict"]
    cat_cols  = art["cat_cols"]
    fi        = art["feature_importance"]

    # 파생 특성
    enriched = dict(inp)
    ord_90   = max(enriched.get("orders_last_90d", 1), 1)
    pg_views = max(enriched.get("page_views_7d", 1), 1)
    em_opens = max(enriched.get("email_opens_30d", 1), 1)
    enriched["order_rate"] = enriched.get("orders_last_30d", 0) / ord_90
    enriched["email_ctr"]  = enriched.get("email_clicks_30d", 0) / em_opens
    enriched["cart_rate"]  = enriched.get("cart_adds_7d", 0) / pg_views
    enriched["rfm_total"]  = (enriched.get("recency_score",3)
                               + enriched.get("frequency_score",3)
                               + enriched.get("monetary_score",3))
    enriched["log_spent"]  = float(np.log1p(enriched.get("total_spent", 0)))

    for col in cat_cols:
        le  = le_dict[col]
        val = str(enriched.get(col, ""))
        enriched[col] = int(le.transform([val])[0]) if val in le.classes_ else 0

    df_inp = pd.DataFrame([enriched])[feat_cols]
    prob   = float(model.predict_proba(df_inp)[0][1])
    seg    = ("HOT" if prob >= 0.70 else "WARM" if prob >= 0.40
              else "COLD" if prob >= 0.20 else "DORMANT")
    desc, rec = SEGMENT_INFO[seg]

    top_fi = sorted(fi.items(), key=lambda x: -x[1])[:5]
    factors = [f"{name}: 입력값={enriched.get(name,0):.2f} (중요도 {imp:.4f})"
               for name, imp in top_fi]

    return {
        "purchase_probability": round(prob, 5),
        "will_purchase":        prob >= 0.5,
        "segment":              seg,
        "segment_description":  desc,
        "top_factors":          factors,
        "recommendation":       rec,
        "model_version":        version,
    }
