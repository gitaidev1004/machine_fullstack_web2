# ============================================================
# API 라우터: app/routers/recommend.py
# ============================================================
from fastapi import APIRouter, HTTPException
from app.schemas.rec import RecommendRequest, RecommendResponse
from app.services.rec_service import get_recommendations

router = APIRouter(tags=["영화 추천"])


@router.post("/recommend", response_model=RecommendResponse, summary="사용자 맞춤 추천")
async def recommend(req: RecommendRequest):
    try:
        return get_recommendations(req.dict())
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@router.get("/recommend/{user_id}", summary="빠른 추천 조회")
async def recommend_get(user_id: int, top_n: int = 10, genre: str = None):
    try:
        return get_recommendations({"user_id":user_id,"top_n":top_n,
                                     "genre":genre,"model_type":"hybrid"})
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@router.get("/movies/{movie_id}/similar", summary="유사 영화 조회")
async def similar_movies(movie_id: int, top_n: int = 10):
    from app.services.rec_service import load_model
    try:
        art  = load_model()
        csim = art["content_sim_df"]
        mdf  = art["movies_df"]
        if movie_id not in csim.index:
            raise HTTPException(404, "영화를 찾을 수 없습니다")
        sims = csim.loc[movie_id].drop(movie_id).sort_values(ascending=False).head(top_n)
        items = []
        for mid, sim_score in sims.items():
            row = mdf[mdf['movie_id']==mid]
            if not row.empty:
                r = row.iloc[0]
                items.append({"movie_id":int(mid),"title":str(r['title']),
                               "genres":str(r.get('genres','')),"similarity":round(float(sim_score),4)})
        src = mdf[mdf['movie_id']==movie_id].iloc[0]
        return {"movie_id":movie_id,"title":str(src['title']),"similar_movies":items}
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@router.get("/health")
async def health(): return {"status": "ok"}
