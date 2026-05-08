"""
api/schemas/message.py
Pydantic 입출력 스키마 정의

2장 나이브 베이즈 — 스팸 분류 시스템
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List


# ──────────────────────────────────────
# 요청 스키마
# ──────────────────────────────────────

class MessageInput(BaseModel):
    """단일 메시지 스팸 분류 요청"""
    text: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="분류할 텍스트 메시지",
        example="Congratulations! You won a FREE prize!",
    )
    source: Optional[str] = Field(
        default="api",
        description="요청 출처 (api / web / batch)",
    )

    @validator("text")
    def text_not_empty(cls, v):
        stripped = v.strip()
        if not stripped:
            raise ValueError("텍스트가 비어 있습니다.")
        return stripped

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Congratulations! You won a FREE prize! Call NOW!",
                "source": "api",
            }
        }


class BatchInput(BaseModel):
    """배치 메시지 스팸 분류 요청"""
    texts: List[str] = Field(
        ...,
        min_items=1,
        max_items=100,
        description="분류할 메시지 목록 (최대 100건)",
    )
    source: str = Field(default="batch", description="요청 출처")

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "Win a FREE iPhone NOW!",
                    "Dinner tonight at 7pm?",
                    "URGENT: Verify your account immediately!",
                ],
                "source": "batch",
            }
        }


class FeedbackInput(BaseModel):
    """사용자 피드백 요청"""
    feedback: str = Field(
        ...,
        description="피드백 값: '정답' 또는 '오답'",
        example="오답",
    )

    @validator("feedback")
    def validate_feedback(cls, v):
        if v not in ("정답", "오답"):
            raise ValueError("feedback은 '정답' 또는 '오답'이어야 합니다.")
        return v


# ──────────────────────────────────────
# 응답 스키마
# ──────────────────────────────────────

class ClassificationResult(BaseModel):
    """단일 메시지 분류 응답"""
    log_id:     int
    prediction: str            # 'spam' or 'ham'
    is_spam:    bool
    spam_prob:  float          # 0.0 ~ 1.0
    ham_prob:   float
    confidence: str            # 'high' / 'medium' / 'low'
    message:    str
    text_clean: str


class SingleResult(BaseModel):
    """배치 응답 내 개별 결과"""
    text:       str
    prediction: str
    is_spam:    bool
    spam_prob:  float
    ham_prob:   float
    confidence: str


class BatchResult(BaseModel):
    """배치 분류 응답"""
    total:      int
    spam_count: int
    ham_count:  int
    results:    List[SingleResult]


class FeedbackResult(BaseModel):
    """피드백 저장 응답"""
    log_id:  int
    feedback: str
    success:  bool
    message:  str


class HealthResponse(BaseModel):
    """서비스 상태 확인 응답"""
    status:  str
    service: str
    version: str
    model_loaded: bool
