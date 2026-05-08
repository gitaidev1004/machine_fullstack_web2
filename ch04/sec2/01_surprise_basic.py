# ============================================================
# Surprise 7종 알고리즘 비교 + Top-N 추천
# ============================================================
import numpy as np
import pandas as pd
import time
from surprise import (Dataset, Reader, SVD, SVDpp,
                       KNNBasic, KNNWithMeans, KNNWithZScore,
                       NMF, SlopeOne, CoClustering, accuracy)
from surprise.model_selection import cross_validate, train_test_split

np.random.seed(42)
rng = np.random.RandomState(42)

# 합성 평점 데이터 생성
n_users, n_movies, n_ratings = 100, 50, 800
users   = rng.randint(1, n_users+1, n_ratings)
movies  = rng.randint(1, n_movies+1, n_ratings)
ratings = rng.choice([1,2,3,4,5], n_ratings, p=[0.05,0.10,0.20,0.35,0.30])

df_r = pd.DataFrame({'user_id':users,'movie_id':movies,'rating':ratings}
                    ).drop_duplicates(['user_id','movie_id'])
print(f"평점 데이터: {len(df_r)}개  사용자: {df_r.user_id.nunique()}명  영화: {df_r.movie_id.nunique()}편")
print(f"밀도: {len(df_r)/(n_users*n_movies)*100:.1f}%")

reader  = Reader(rating_scale=(1,5))
dataset = Dataset.load_from_df(df_r[['user_id','movie_id','rating']], reader)
trainset, testset = train_test_split(dataset, test_size=0.2, random_state=42)

# 알고리즘 비교
algorithms = {
    'SVD (k=50)':              SVD(n_factors=50, n_epochs=30, lr_all=0.005, reg_all=0.02, random_state=42),
    'SVD++ (k=20)':            SVDpp(n_factors=20, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42),
    'KNN User-Based Pearson':  KNNWithMeans(k=40, sim_options={'name':'pearson','user_based':True}),
    'KNN Item-Based Cosine':   KNNWithMeans(k=40, sim_options={'name':'cosine', 'user_based':False}),
    'NMF':                     NMF(n_factors=15, n_epochs=50, random_state=42),
    'SlopeOne':                SlopeOne(),
    'CoClustering':            CoClustering(n_cltr_u=5, n_cltr_i=5, random_state=42),
}

print(f"\n{'알고리즘':35s} | {'RMSE':>8} | {'MAE':>8} | {'시간(초)':>8}")
print("-" * 70)
for name, algo in algorithms.items():
    t0 = time.time()
    cv = cross_validate(algo, dataset, measures=['RMSE','MAE'], cv=3, verbose=False)
    elapsed = time.time() - t0
    rmse = cv['test_rmse'].mean()
    mae  = cv['test_mae'].mean()
    print(f"{name:35s} | {rmse:8.4f} | {mae:8.4f} | {elapsed:8.2f}")

# SVD Top-N 추천 함수
def get_top_n(model, user_id, all_items, rated_items, n=10):
    unrated  = [i for i in all_items if i not in rated_items]
    preds    = [(i, model.predict(user_id, i).est) for i in unrated]
    preds.sort(key=lambda x: -x[1])
    return preds[:n]

svd = SVD(n_factors=50, n_epochs=30, lr_all=0.005, reg_all=0.02, random_state=42)
svd.fit(trainset)

user1_rated = set(df_r[df_r.user_id==1]['movie_id'])
all_movies  = set(df_r['movie_id'].unique())
top10 = get_top_n(svd, 1, all_movies, user1_rated, n=10)
print(f"\n사용자 1 Top-10 추천:")
for rank, (mid, est) in enumerate(top10, 1):
    print(f"  {rank:2d}위. 영화 {mid:3d}: 예측 평점 {est:.3f}")
