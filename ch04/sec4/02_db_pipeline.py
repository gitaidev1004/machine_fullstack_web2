# ============================================================
# DB → SVD + Hybrid 추천 + 모델 저장
# ============================================================
import pandas as pd
import numpy as np
import psycopg2, psycopg2.extras, joblib, os
from contextlib import contextmanager
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split

DB_CONFIG = {
    "host":     os.getenv("DB_HOST",  "localhost"),
    "port":     int(os.getenv("DB_PORT",  "5432")),
    "database": os.getenv("DB_NAME",  "company"),
    "user":     os.getenv("DB_USER",  "mluser"),
    "password": os.getenv("DB_PASS",  "mlpassword"),
}

@contextmanager
def get_db_connection():
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    finally:
        if conn and not conn.closed:
            conn.close()


def load_ratings_from_db():
    with get_db_connection() as conn:
        df = pd.read_sql_query("""
            SELECT r.user_id, r.movie_id, r.rating
            FROM ratings r
            WHERE r.user_id IN (
                SELECT user_id FROM ratings GROUP BY user_id HAVING COUNT(*) >= 5
            )
            ORDER BY r.rating_id
        """, conn)
        movies_df = pd.read_sql_query(
            "SELECT movie_id, title, genres FROM movies ORDER BY movie_id", conn)
    print(f"로드: {len(df):,}건  사용자: {df.user_id.nunique()}명")
    return df, movies_df


def build_content_sim(movies_df):
    tfidf  = TfidfVectorizer()
    genres = movies_df['genres'].fillna('').str.replace('|',' ',regex=False)
    mat    = tfidf.fit_transform(genres)
    sim    = cosine_similarity(mat)
    return pd.DataFrame(sim, index=movies_df['movie_id'], columns=movies_df['movie_id'])


def train_svd_model(df_ratings):
    reader   = Reader(rating_scale=(0.5, 5.0))
    dataset  = Dataset.load_from_df(df_ratings[['user_id','movie_id','rating']], reader)
    trainset, testset = train_test_split(dataset, test_size=0.2, random_state=42)

    svd = SVD(n_factors=100, n_epochs=30, lr_all=0.005, reg_all=0.02,
              biased=True, random_state=42)
    svd.fit(trainset)
    preds   = svd.test(testset)
    rmse_te = accuracy.rmse(preds, verbose=False)
    mae_te  = accuracy.mae(preds,  verbose=False)
    print(f"SVD RMSE: {rmse_te:.4f}  MAE: {mae_te:.4f}")
    return svd, float(rmse_te), float(mae_te)


def hybrid_recommend(user_id, svd, content_sim_df, df_ratings, movies_df,
                      cf_weight=0.7, cb_weight=0.3, top_n=20):
    all_movies   = set(df_ratings['movie_id'].unique())
    rated_movies = set(df_ratings[df_ratings['user_id']==user_id]['movie_id'])
    liked_movies = set(df_ratings[(df_ratings['user_id']==user_id) &
                                   (df_ratings['rating']>=4)]['movie_id'])
    unrated = list(all_movies - rated_movies)

    cf_scores = {mid: svd.predict(user_id, mid).est for mid in unrated}
    cb_scores = {}
    for mid in unrated:
        if liked_movies and mid in content_sim_df.columns:
            sims = [content_sim_df.loc[l, mid] for l in liked_movies
                    if l in content_sim_df.index]
            cb_scores[mid] = np.mean(sims)*5 if sims else 2.5
        else:
            cb_scores[mid] = 2.5

    hybrid = {mid: cf_weight*cf_scores[mid] + cb_weight*cb_scores[mid]
              for mid in unrated}
    return sorted(hybrid.items(), key=lambda x: -x[1])[:top_n]


def save_recommendations_to_db(user_id, recs, model_type='Hybrid'):
    sql = """
        INSERT INTO recommendations (user_id, movie_id, model_type, pred_rating, rec_rank)
        VALUES (%(user_id)s, %(movie_id)s, %(model_type)s, %(pred_rating)s, %(rec_rank)s)
        ON CONFLICT (user_id, movie_id, model_type)
        DO UPDATE SET pred_rating=EXCLUDED.pred_rating, rec_rank=EXCLUDED.rec_rank,
                      generated_at=CURRENT_TIMESTAMP
    """
    records = [{'user_id':user_id,'movie_id':int(mid),'model_type':model_type,
                 'pred_rating':round(float(s),4),'rec_rank':i+1}
               for i,(mid,s) in enumerate(recs)]
    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_batch(cur, sql, records, page_size=100)
        conn.commit()


def train_full_pipeline():
    df_ratings, movies_df = load_ratings_from_db()
    content_sim_df        = build_content_sim(movies_df)
    svd, rmse, mae        = train_svd_model(df_ratings)

    # 샘플 사용자 추천 캐싱
    sample_users = df_ratings['user_id'].value_counts().head(10).index.tolist()
    for uid in sample_users:
        recs = hybrid_recommend(uid, svd, content_sim_df, df_ratings, movies_df)
        save_recommendations_to_db(uid, recs, 'Hybrid')
    print(f"{len(sample_users)}명 추천 DB 저장 완료")

    os.makedirs("models", exist_ok=True)
    artifact = {
        'svd_model':       svd,
        'content_sim_df':  content_sim_df,
        'movies_df':       movies_df,
        'ratings_df':      df_ratings,
        'cf_weight':       0.7, 'cb_weight': 0.3,
        'model_version':   'v2.0',
        'test_rmse':       rmse, 'test_mae': mae,
    }
    joblib.dump(artifact, "models/rec_system_v2.joblib", compress=3)
    print("모델 저장: models/rec_system_v2.joblib")
    return svd


if __name__ == "__main__":
    train_full_pipeline()
