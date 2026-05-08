# ============================================================
# Pydantic 스키마: app/schemas/rec.py
# ============================================================
from pydantic import BaseModel, Field
from typing import List, Optional


class RecommendRequest(BaseModel):
    user_id:    int   = Field(..., ge=1)
    top_n:      int   = Field(10, ge=1, le=50)
    genre:      Optional[str] = Field(None)
    model_type: str   = Field("hybrid")

    class Config:
        schema_extra = {"example": {"user_id":42,"top_n":10,"genre":None,"model_type":"hybrid"}}


class MovieRecommendation(BaseModel):
    rank:        int
    movie_id:    int
    title:       str
    genres:      str
    pred_rating: float
    reason:      str


class SimilarUser(BaseModel):
    user_id:    int
    similarity: float


class RecommendResponse(BaseModel):
    user_id:         int
    model_type:      str
    total_returned:  int
    recommendations: List[MovieRecommendation]
    similar_users:   List[SimilarUser]
