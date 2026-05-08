# ============================================================
# API 라우터: app/routers/recommend.py
# ============================================================
from fastapi import APIRouter, HTTPException
from app.schemas.shop import RecommendRequest, RecommendResponse
from app.services.rule_service import get_recommendations, get_top_rules, load_rules

router = APIRouter(tags=["상품 추천"])


@router.post("/recommend/products", response_model=RecommendResponse,
             summary="장바구니 기반 상품 추천")
async def recommend(req: RecommendRequest):
    try:
        recs = get_recommendations(req.product_ids, req.top_n,
                                    req.min_confidence, req.min_lift)
        art  = load_rules()
        return {"input_products": req.product_ids, "recommendations": recs,
                "total_found": len(recs), "model_version": art["model_version"]}
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@router.get("/rules/top", summary="상위 연관 규칙 조회")
async def top_rules(n: int = 20, metric: str = "lift"):
    try:
        return get_top_rules(n=n, metric=metric)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@router.get("/products/{product_id}/rules", summary="특정 상품 연관 규칙")
async def product_rules(product_id: str, top_n: int = 10):
    try:
        art   = load_rules()
        rules = art["rules"]
        prods = art["products"]
        matched = []
        for _, row in rules.iterrows():
            ant = frozenset(row['antecedents'])
            con = frozenset(row['consequents'])
            if product_id in ant or product_id in con:
                matched.append({
                    'antecedents': [prods.get(p,p) for p in ant],
                    'consequents': [prods.get(p,p) for p in con],
                    'support':    round(float(row['support']),    4),
                    'confidence': round(float(row['confidence']), 4),
                    'lift':       round(float(row['lift']),        4),
                })
        matched.sort(key=lambda x: -x['lift'])
        return matched[:top_n]
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@router.get("/health")
async def health(): return {"status": "ok"}
