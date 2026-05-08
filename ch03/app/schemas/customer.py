"""
app/schemas/customer.py
Pydantic 입출력 스키마 — 요청/응답 데이터 검증
"""

from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional


class CustomerInput(BaseModel):
    """고객 PCA 분석 입력 스키마"""

    total_amount:    float = Field(..., ge=0,        description="총 구매금액 (원)")
    purchase_count:  int   = Field(..., ge=0, le=500, description="총 구매 횟수")
    avg_amount:      float = Field(..., ge=0,        description="평균 구매금액 (원)")
    recency_days:    float = Field(..., ge=0, le=730, description="최근 구매 이후 경과 일수")
    max_single:      float = Field(..., ge=0,        description="최대 단건 구매금액 (원)")
    visit_count:     int   = Field(..., ge=0, le=1000, description="총 방문 횟수")
    avg_duration:    float = Field(..., ge=0, le=300,  description="평균 체류시간 (분)")
    click_count:     int   = Field(..., ge=0,        description="총 클릭 수")
    cart_add:        int   = Field(..., ge=0,        description="장바구니 추가 횟수")
    review_count:    int   = Field(..., ge=0,        description="리뷰 작성 횟수")
    age:             float = Field(..., ge=14, le=90, description="나이")
    tenure_months:   float = Field(..., ge=0, le=120, description="서비스 이용 기간 (개월)")

    @validator("avg_amount", always=True)
    def avg_amount_reasonable(cls, v, values):
        if "total_amount" in values and "purchase_count" in values:
            pc = values["purchase_count"]
            ta = values["total_amount"]
            if pc > 0 and v > ta * 2:
                raise ValueError("평균 구매금액이 총 구매금액보다 클 수 없습니다")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "total_amount":   350000,
                "purchase_count": 12,
                "avg_amount":     29167,
                "recency_days":   8,
                "max_single":     89000,
                "visit_count":    25,
                "avg_duration":   18.5,
                "click_count":    72,
                "cart_add":       14,
                "review_count":   5,
                "age":            32.0,
                "tenure_months":  24.0,
            }
        }


class PCAResult(BaseModel):
    """PCA 분석 결과 응답 스키마"""
    pc_values:       List[float]         # 주성분 값 목록
    cluster_label:   int                 # K-Means 클러스터 번호
    cluster_name:    str                 # 클러스터 해석 이름
    anomaly_score:   float               # 재구성 오류 점수
    is_anomaly:      bool                # 이상치 여부
    explained_var:   float               # 사용된 EVR 합계
    feature_contrib: Dict[str, float]    # 특성별 PC1 기여도


class ClusterStat(BaseModel):
    """클러스터 통계 스키마"""
    cluster_label:      int
    total_customers:    int
    anomaly_count:      int
    avg_total_amount:   Optional[float]
    avg_purchase_count: Optional[float]
    avg_recency_days:   Optional[float]
    anomaly_rate_pct:   Optional[float]


class DashboardStats(BaseModel):
    """대시보드 통계 응답 스키마"""
    total_customers: int
    anomaly_count:   int
    cluster_stats:   List[ClusterStat]
    evr_chart_data:  Dict            # Scree plot용 데이터
