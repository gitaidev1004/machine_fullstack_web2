"""
api/routers/classify.py
스팸 분류 API 라우터

엔드포인트:
  POST /api/v1/predict         — 단일 메시지 분류
  POST /api/v1/predict/batch   — 배치 메시지 분류
  GET  /api/v1/stats           — 스팸 통계 조회
  PATCH /api/v1/predict/{id}/feedback — 사용자 피드백 저장
  GET  /api/v1/health          — 서비스 상태 확인

2장 나이브 베이즈 — 스팸 분류 시스템
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import APIRouter, HTTPException
from api.schemas.message import (
    MessageInput,
    BatchInput,
    FeedbackInput,
    ClassificationResult,
    BatchResult,
    SingleResult,
    FeedbackResult,
    HealthResponse,
)
from api.services.spam_service import classify_message, classify_batch, get_pipeline
from db.message_store import get_spam_statistics, save_feedback

router = APIRouter(tags=["스팸 분류"])


# ──────────────────────────────────────
# POST /predict — 단일 메시지 분류
# ──────────────────────────────────────
@router.post(
    "/predict",
    response_model=ClassificationResult,
    summary="단일 메시지 스팸 분류",
    description="텍스트 메시지를 입력하면 스팸 여부와 확률을 반환합니다.",
)
async def predict(data: MessageInput):
    try:
        result = classify_message(data.text, data.source or "api")
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"분류 오류: {e}")


# ──────────────────────────────────────
# POST /predict/batch — 배치 분류
# ──────────────────────────────────────
@router.post(
    "/predict/batch",
    response_model=BatchResult,
    summary="배치 메시지 스팸 분류",
    description="여러 메시지를 한 번에 분류합니다 (최대 100건).",
)
async def predict_batch(data: BatchInput):
    try:
        results = classify_batch(data.texts, data.source)
        spam_count = sum(1 for r in results if r["is_spam"])
        single_results = [
            SingleResult(
                text=r["text_clean"][:100],
                prediction=r["prediction"],
                is_spam=r["is_spam"],
                spam_prob=r["spam_prob"],
                ham_prob=r["ham_prob"],
                confidence=r["confidence"],
            )
            for r in results
        ]
        return BatchResult(
            total=len(results),
            spam_count=spam_count,
            ham_count=len(results) - spam_count,
            results=single_results,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"배치 분류 오류: {e}")


# ──────────────────────────────────────
# GET /stats — 스팸 통계
# ──────────────────────────────────────
@router.get(
    "/stats",
    summary="스팸 통계 조회",
    description="전체·일별·시간대별 스팸 통계를 반환합니다.",
)
async def get_stats():
    try:
        return get_spam_statistics()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"통계 조회 오류: {e}")


# ──────────────────────────────────────
# PATCH /predict/{log_id}/feedback — 피드백
# ──────────────────────────────────────
@router.patch(
    "/predict/{log_id}/feedback",
    response_model=FeedbackResult,
    summary="분류 결과 피드백 저장",
    description="분류 결과에 대해 '정답' 또는 '오답' 피드백을 저장합니다.",
)
async def submit_feedback(log_id: int, data: FeedbackInput):
    try:
        success = save_feedback(log_id, data.feedback)
        if not success:
            raise HTTPException(status_code=404, detail=f"log_id={log_id} 를 찾을 수 없습니다.")
        return FeedbackResult(
            log_id=log_id,
            feedback=data.feedback,
            success=True,
            message=f"log_id={log_id} 피드백 저장 완료",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"피드백 저장 오류: {e}")


# ──────────────────────────────────────
# GET /health — 서비스 상태
# ──────────────────────────────────────
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="서비스 상태 확인",
)
async def health():
    try:
        get_pipeline()
        model_loaded = True
    except Exception:
        model_loaded = False

    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        service="스팸분류API",
        version="1.0.0",
        model_loaded=model_loaded,
    )
