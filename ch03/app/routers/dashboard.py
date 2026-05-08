"""
app/routers/dashboard.py
대시보드 라우터 — 집계 통계 및 시각화 데이터 API
"""

from fastapi import APIRouter
from app.services.db_service import get_dashboard_stats

router = APIRouter(tags=["대시보드"])


@router.get(
    "/dashboard/stats",
    summary="대시보드 집계 통계 조회",
    description="총 고객 수, 클러스터 분포, 이상치 수, Scree plot용 EVR 데이터를 반환합니다.",
)
async def dashboard_stats():
    return await get_dashboard_stats()
