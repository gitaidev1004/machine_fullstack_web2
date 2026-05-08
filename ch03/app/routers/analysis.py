"""
app/routers/analysis.py
PCA 분석 라우터 — 고객 데이터 변환 및 세그먼트 분류 API
"""

from fastapi import APIRouter, HTTPException
from app.schemas.customer import CustomerInput, PCAResult
from app.services.pca_service import transform_customer, get_model_info
from app.services.db_service import get_anomaly_customers, get_cluster_stats

router = APIRouter(tags=["PCA 분석"])


@router.post(
    "/analyze",
    response_model=PCAResult,
    summary="고객 데이터 PCA 변환 및 세그먼트 분류",
    description=(
        "고객의 행동/구매 데이터를 입력받아 PCA 변환을 수행하고, "
        "K-Means 클러스터 분류 및 이상치 여부를 반환합니다."
    ),
)
async def analyze_customer(data: CustomerInput):
    try:
        result = transform_customer(data.model_dump())
        return result
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="모델 파일을 찾을 수 없습니다. ch03/03_customer_pca.py를 먼저 실행하세요."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/model-info",
    summary="PCA 모델 메타 정보 조회",
)
async def model_info():
    """로드된 PCA 모델의 구성 정보(주성분 수, EVR 등) 반환"""
    try:
        return get_model_info()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="모델이 로드되지 않았습니다.")


@router.get(
    "/cluster-profile",
    summary="클러스터별 고객 프로파일 조회",
)
async def cluster_profile():
    """DB에서 클러스터별 평균 통계를 조회합니다."""
    return await get_cluster_stats()


@router.get(
    "/anomalies",
    summary="이상치 고객 목록 조회",
)
async def get_anomalies(limit: int = 20):
    """
    재구성 오류 점수 기준 상위 이상치 고객 목록을 반환합니다.
    - limit: 반환할 최대 고객 수 (기본값: 20)
    """
    return await get_anomaly_customers(limit)
