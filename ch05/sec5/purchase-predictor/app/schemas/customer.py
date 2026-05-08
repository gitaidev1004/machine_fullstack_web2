# ============================================================
# Pydantic 스키마: app/schemas/customer.py
# ============================================================
from pydantic import BaseModel, Field
from typing import List
from enum import Enum


class MembershipTier(str, Enum):
    BRONZE = "Bronze"
    SILVER = "Silver"
    GOLD   = "Gold"
    VIP    = "VIP"


class CustomerInput(BaseModel):
    total_orders:           int   = Field(..., ge=0)
    total_spent:            float = Field(..., ge=0)
    avg_order_value:        float = Field(..., ge=0)
    days_since_last_order:  int   = Field(..., ge=0)
    orders_last_30d:        int   = Field(0, ge=0)
    orders_last_90d:        int   = Field(0, ge=0)
    page_views_7d:          int   = Field(0, ge=0)
    cart_adds_7d:           int   = Field(0, ge=0)
    email_opens_30d:        int   = Field(0, ge=0)
    email_clicks_30d:       int   = Field(0, ge=0)
    recency_score:          int   = Field(3, ge=1, le=5)
    frequency_score:        int   = Field(3, ge=1, le=5)
    monetary_score:         int   = Field(3, ge=1, le=5)
    fav_category:           str   = Field("전자제품")
    membership_tier:        MembershipTier = Field(MembershipTier.BRONZE)
    gender:                 str   = Field("M")
    age_group:              str   = Field("30s")
    region:                 str   = Field("서울")

    class Config:
        schema_extra = {
            "example": {
                "total_orders": 25, "total_spent": 1500000,
                "avg_order_value": 60000, "days_since_last_order": 3,
                "orders_last_30d": 4, "orders_last_90d": 10,
                "page_views_7d": 30, "cart_adds_7d": 5,
                "email_opens_30d": 8, "email_clicks_30d": 3,
                "recency_score": 5, "frequency_score": 4, "monetary_score": 4,
                "fav_category": "전자제품", "membership_tier": "Gold",
                "gender": "M", "age_group": "30s", "region": "서울"
            }
        }


class PurchasePrediction(BaseModel):
    purchase_probability: float
    will_purchase:        bool
    segment:              str     # HOT / WARM / COLD / DORMANT
    segment_description:  str
    top_factors:          List[str]
    recommendation:       str
    model_version:        str
