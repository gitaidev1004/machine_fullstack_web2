"""
api/routers/monitor.py
성능 모니터링 및 드리프트 감지 라우터

엔드포인트:
  GET /api/v1/monitor/performance — 피드백 기반 정확도 추정
  GET /api/v1/monitor/drift       — 데이터 드리프트 감지
  GET /api/v1/monitor/logs        — 최근 분류 로그 조회

2장 나이브 베이즈 — 스팸 분류 시스템
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import APIRouter, HTTPException, Query
from db.message_store import get_performance_estimate, get_spam_statistics, get_recent_logs

router = APIRouter(prefix="/monitor", tags=["모니터링"])


@router.get(
    "/performance",
    summary="모델 성능 현황",
    description="사용자 피드백을 기반으로 최근 7일간의 추정 정확도를 반환합니다.",
)
async def get_performance():
    try:
        return get_performance_estimate()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/drift",
    summary="데이터 드리프트 감지",
    description="일별 스팸 비율 변화를 분석하여 드리프트 여부를 반환합니다.",
)
async def check_drift():
    try:
        stats = get_spam_statistics()
        daily = stats.get("daily", [])
        rates = [
            float(d["spam_rate_pct"])
            for d in daily
            if d.get("spam_rate_pct") is not None
        ]
        drift_detected = (max(rates) - min(rates) > 20) if len(rates) >= 7 else False
        return {
            "trend":          daily[:14],
            "drift_detected": drift_detected,
            "rate_range":     {
                "min": min(rates) if rates else None,
                "max": max(rates) if rates else None,
            },
            "message": (
                "⚠️ 드리프트 감지됨 — 모델 점검 필요"
                if drift_detected else
                "✅ 정상 — 스팸 비율 안정적"
            ),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/logs",
    summary="최근 분류 로그 조회",
    description="최근 분류 결과 로그를 조회합니다.",
)
async def get_logs(limit: int = Query(default=20, ge=1, le=200)):
    try:
        logs = get_recent_logs(limit)
        return {"count": len(logs), "logs": logs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
