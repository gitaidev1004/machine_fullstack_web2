# ============================================================
# rec_users / movies / ratings 더미 데이터 삽입
# ============================================================
import numpy as np
import psycopg2, psycopg2.extras
from contextlib import contextmanager
import os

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

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS rec_users (
    user_id     SERIAL       PRIMARY KEY,
    username    VARCHAR(100) NOT NULL UNIQUE,
    email       VARCHAR(200),
    age         SMALLINT     CHECK (age BETWEEN 1 AND 120),
    gender      CHAR(1)      CHECK (gender IN ('M','F','O')),
    occupation  VARCHAR(50),
    signup_at   TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS movies (
    movie_id    SERIAL       PRIMARY KEY,
    title       VARCHAR(300) NOT NULL,
    year        SMALLINT,
    genres      VARCHAR(200),
    director    VARCHAR(100),
    avg_rating  NUMERIC(4,3) DEFAULT 0,
    n_ratings   INTEGER      DEFAULT 0,
    created_at  TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ratings (
    rating_id   BIGSERIAL    PRIMARY KEY,
    user_id     INTEGER      REFERENCES rec_users(user_id),
    movie_id    INTEGER      REFERENCES movies(movie_id),
    rating      NUMERIC(3,1) NOT NULL CHECK (rating BETWEEN 0.5 AND 5.0),
    rated_at    TIMESTAMP    DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, movie_id)
);

CREATE TABLE IF NOT EXISTS recommendations (
    rec_id      BIGSERIAL    PRIMARY KEY,
    user_id     INTEGER      REFERENCES rec_users(user_id),
    movie_id    INTEGER      REFERENCES movies(movie_id),
    model_type  VARCHAR(30)  DEFAULT 'SVD',
    pred_rating NUMERIC(5,4) NOT NULL,
    rec_rank    SMALLINT     NOT NULL,
    generated_at TIMESTAMP   DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, movie_id, model_type)
);

CREATE INDEX IF NOT EXISTS idx_ratings_user  ON ratings(user_id);
CREATE INDEX IF NOT EXISTS idx_ratings_movie ON ratings(movie_id);
CREATE INDEX IF NOT EXISTS idx_rec_user      ON recommendations(user_id);
"""

GENRES_LIST  = ['Action','Comedy','Drama','Sci-Fi','Thriller','Romance','Horror']
OCCUPATIONS  = ['student','programmer','educator','scientist','artist','engineer']


def generate_and_insert(n_users=943, n_movies=1682, n_ratings=100000, seed=42):
    rng = np.random.RandomState(seed)

    # 사용자
    user_recs = [{'username':f'user_{i:04d}','email':f'user{i}@ex.com',
                   'age':int(rng.randint(15,70)),
                   'gender':rng.choice(['M','F','O'],p=[0.55,0.43,0.02]),
                   'occupation':rng.choice(OCCUPATIONS)} for i in range(1, n_users+1)]

    # 영화
    movie_recs = [{'title':f'영화_{i:04d}','year':int(rng.randint(1970,2024)),
                    'genres':'|'.join(rng.choice(GENRES_LIST, rng.randint(1,4), replace=False)),
                    'director':f'감독_{rng.randint(1,200):03d}'} for i in range(1, n_movies+1)]

    # 평점 (Long-Tail)
    probs = np.exp(-np.arange(n_movies)*0.003); probs /= probs.sum()
    r_users   = rng.randint(1, n_users+1, n_ratings)
    r_movies  = rng.choice(n_movies, n_ratings, p=probs) + 1
    r_vals    = rng.choice([1,2,3,4,5], n_ratings, p=[0.05,0.10,0.20,0.40,0.25])
    seen = set()
    rating_recs = []
    for u, m, r in zip(r_users, r_movies, r_vals):
        if (u, m) not in seen:
            seen.add((u, m))
            rating_recs.append({'user_id':int(u),'movie_id':int(m),'rating':float(r)})

    print(f"생성: 사용자 {len(user_recs)}명  영화 {len(movie_recs)}편  평점 {len(rating_recs):,}건")

    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("TRUNCATE TABLE recommendations, ratings, movies, rec_users RESTART IDENTITY CASCADE")

        psycopg2.extras.execute_batch(cur, """
            INSERT INTO rec_users (username,email,age,gender,occupation)
            VALUES (%(username)s,%(email)s,%(age)s,%(gender)s,%(occupation)s)
        """, user_recs, page_size=200)

        psycopg2.extras.execute_batch(cur, """
            INSERT INTO movies (title,year,genres,director)
            VALUES (%(title)s,%(year)s,%(genres)s,%(director)s)
        """, movie_recs, page_size=200)

        psycopg2.extras.execute_batch(cur, """
            INSERT INTO ratings (user_id,movie_id,rating)
            VALUES (%(user_id)s,%(movie_id)s,%(rating)s)
            ON CONFLICT (user_id,movie_id) DO NOTHING
        """, rating_recs, page_size=1000)

        conn.commit()
        cur.execute("SELECT COUNT(*) FROM ratings")
        print(f"DB 삽입 완료: 평점 {cur.fetchone()[0]:,}건")


def create_tables():
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(CREATE_SQL)
        conn.commit()
    print("테이블 생성 완료")


if __name__ == "__main__":
    create_tables()
    generate_and_insert()
