# ============================================================
# API 라우터: app/routers/predict.py
# ============================================================
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from app.schemas.customer import CustomerInput, PurchasePrediction
from app.services.ml_service import predict_purchase
import logging

logger = logging.getLogger(__name__)
router = APIRouter(tags=["구매 예측"])


@router.post("/predict/purchase", response_model=PurchasePrediction,
             summary="고객 구매 가능성 예측")
async def predict(customer: CustomerInput, background_tasks: BackgroundTasks):
    try:
        return predict_purchase(customer.dict())
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"예측 오류: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/feature-importance", summary="Feature Importance 차트 (Base64)")
async def feature_importance():
    from app.services.ml_service import load_model
    from app.services.viz_service import generate_feature_importance_chart
    try:
        art  = load_model()
        fi   = art["feature_importance"]
        img  = generate_feature_importance_chart(list(fi.keys()), list(fi.values()))
        return JSONResponse({"image": img})
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/model/info", summary="모델 정보 조회")
async def model_info():
    from app.services.ml_service import load_model
    try:
        art = load_model()
        return {"version": art["model_version"], "test_auc": art["test_auc"],
                "n_features": len(art["feat_cols"])}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/health")
async def health(): return {"status": "ok"}
