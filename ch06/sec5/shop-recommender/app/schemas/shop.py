# ============================================================
# Pydantic 스키마: app/schemas/shop.py
# ============================================================
from pydantic import BaseModel, Field
from typing import List


class RecommendRequest(BaseModel):
    product_ids:    List[str] = Field(..., description="장바구니 상품 ID 목록")
    top_n:          int       = Field(5, ge=1, le=20)
    min_confidence: float     = Field(0.3, ge=0.0, le=1.0)
    min_lift:       float     = Field(1.0, ge=0.0)

    class Config:
        schema_extra = {"example": {
            "product_ids": ["P001","P012"],
            "top_n": 5, "min_confidence": 0.4, "min_lift": 1.2
        }}


class RecommendedProduct(BaseModel):
    product_id:   str
    product_name: str
    confidence:   float
    lift:         float
    support:      float
    reason:       str


class RecommendResponse(BaseModel):
    input_products:  List[str]
    recommendations: List[RecommendedProduct]
    total_found:     int
    model_version:   str
