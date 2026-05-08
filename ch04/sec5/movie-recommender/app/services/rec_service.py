# ============================================================
# 추천 서비스: app/services/rec_service.py
# ============================================================
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

CACHE = {}


def load_model(version: str = "v2.0"):
    if version not in CACHE:
        p = Path(f"models/rec_system_{version}.joblib")
        if not p.exists():
            raise FileNotFoundError(
                f"모델 없음: {p}\n"
                "section_7_4/03_db_pipeline.py 를 먼저 실행하세요."
            )
        CACHE[version] = joblib.load(p)
    return CACHE[version]


def _get_similar_users(user_id: int, svd_model, n: int = 5) -> list:
    try:
        pu      = svd_model.pu
        raw_uid = svd_model.trainset.to_inner_uid(user_id)
        vec     = pu[raw_uid].reshape(1, -1)
        sims    = cosine_similarity(vec, pu)[0]
        top_idx = np.argsort(sims)[::-1][1:n+1]
        result  = []
        for idx in top_idx:
            try:
                raw = svd_model.trainset.to_raw_uid(idx)
                result.append({"user_id": int(raw), "similarity": round(float(sims[idx]), 4)})
            except ValueError:
                pass
        return result
    except Exception:
        return []


def get_recommendations(req: dict, version: str = "v2.0") -> dict:
    art        = load_model(version)
    svd        = art["svd_model"]
    csim       = art["content_sim_df"]
    movies_df  = art["movies_df"]
    ratings_df = art["ratings_df"]
    cf_w       = art["cf_weight"]
    cb_w       = art["cb_weight"]

    user_id    = req["user_id"]
    top_n      = req.get("top_n", 10)
    genre      = req.get("genre")
    model_type = req.get("model_type", "hybrid")

    all_movies   = set(ratings_df['movie_id'].unique())
    rated_movies = set(ratings_df[ratings_df['user_id']==user_id]['movie_id'])
    liked_movies = set(ratings_df[(ratings_df['user_id']==user_id) &
                                   (ratings_df['rating']>=4)]['movie_id'])
    unrated = list(all_movies - rated_movies)

    if genre:
        genre_mids = set(movies_df[movies_df['genres'].str.contains(genre, na=False)]['movie_id'])
        unrated = [m for m in unrated if m in genre_mids]

    if model_type == "popular":
        avg_r = ratings_df.groupby('movie_id')['rating'].mean().to_dict()
        preds = [(mid, avg_r.get(mid, 3.0)) for mid in unrated]
    elif model_type == "svd":
        preds = [(mid, svd.predict(user_id, mid).est) for mid in unrated]
    else:
        cf = {mid: svd.predict(user_id, mid).est for mid in unrated}
        cb = {}
        for mid in unrated:
            if liked_movies and mid in csim.columns:
                s = [csim.loc[l, mid] for l in liked_movies if l in csim.index]
                cb[mid] = np.mean(s)*5 if s else 2.5
            else:
                cb[mid] = 2.5
        preds = [(mid, cf_w*cf[mid] + cb_w*cb[mid]) for mid in unrated]

    preds.sort(key=lambda x: -x[1])
    top_preds = preds[:top_n]

    recs = []
    for rank, (mid, score) in enumerate(top_preds, 1):
        row = movies_df[movies_df['movie_id']==mid]
        if row.empty: continue
        r = row.iloc[0]
        reason = (f"취향 분석 기반 (점수: {score:.2f})" if model_type in ["hybrid","svd"]
                  else f"높은 인기도 (평균: {score:.2f})")
        recs.append({"rank": rank, "movie_id": int(mid),
                     "title": str(r['title']), "genres": str(r.get('genres','')),
                     "pred_rating": round(float(score), 3), "reason": reason})

    sim_users = _get_similar_users(user_id, svd, n=5)
    return {
        "user_id": user_id, "model_type": model_type,
        "total_returned": len(recs), "recommendations": recs,
        "similar_users": sim_users,
    }
