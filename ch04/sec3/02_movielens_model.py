# ============================================================
# SVD GridSearch + 모델 저장
# ============================================================
import numpy as np
import pandas as pd
import joblib, os
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import (train_test_split,
                                       GridSearchCV as SurpriseGS)
from collections import defaultdict

np.random.seed(42)
rng = np.random.RandomState(42)

GENRES = ['Action','Adventure','Animation','Comedy','Crime',
          'Drama','Fantasy','Horror','Romance','Sci-Fi','Thriller']

n_movies, n_users = 1682, 943
movies_df = pd.DataFrame({
    'movie_id': range(1, n_movies+1),
    'title':    [f'영화_{i:04d}' for i in range(1, n_movies+1)],
    'genres':   ['|'.join(rng.choice(GENRES, rng.randint(1,4), replace=False))
                 for _ in range(n_movies)],
})

movie_probs = np.exp(-np.arange(n_movies)*0.003)
movie_probs /= movie_probs.sum()
r_users   = rng.randint(1, n_users+1, 100000)
r_movies  = rng.choice(n_movies, 100000, p=movie_probs) + 1
r_ratings = rng.choice([1,2,3,4,5], 100000, p=[0.05,0.10,0.20,0.40,0.25])
ratings_df = pd.DataFrame({'user_id':r_users,'movie_id':r_movies,'rating':r_ratings}
                           ).drop_duplicates(['user_id','movie_id']).reset_index(drop=True)
print(f"평점 {len(ratings_df):,}건")

reader  = Reader(rating_scale=(1,5))
dataset = Dataset.load_from_df(ratings_df[['user_id','movie_id','rating']], reader)
trainset, testset = train_test_split(dataset, test_size=0.2, random_state=42)

# GridSearchCV
param_grid = {
    'n_factors':  [20, 50, 100],
    'n_epochs':   [20, 30],
    'lr_all':     [0.002, 0.005, 0.01],
    'reg_all':    [0.02, 0.05, 0.1],
}
gs = SurpriseGS(SVD, param_grid, measures=['rmse','mae'], cv=3, n_jobs=-1)
gs.fit(dataset)
print(f"최적 파라미터: {gs.best_params['rmse']}")
print(f"최적 CV RMSE : {gs.best_score['rmse']:.4f}")

best_svd = gs.best_estimator['rmse']
best_svd.fit(trainset)
preds    = best_svd.test(testset)
rmse_te  = accuracy.rmse(preds, verbose=False)
mae_te   = accuracy.mae(preds,  verbose=False)
print(f"테스트 RMSE: {rmse_te:.4f}  MAE: {mae_te:.4f}")

# Precision@K
def precision_recall_at_k(predictions, k=10, threshold=3.5):
    user_preds = defaultdict(list)
    for p in predictions: user_preds[p.uid].append(p)
    precs, recs = [], []
    for uid, ups in user_preds.items():
        ups.sort(key=lambda x: -x.est)
        top_k = ups[:k]
        n_rel_top   = sum(1 for p in top_k if p.r_ui >= threshold)
        n_rel_total = sum(1 for p in ups   if p.r_ui >= threshold)
        precs.append(n_rel_top / k)
        if n_rel_total > 0: recs.append(n_rel_top / n_rel_total)
    return np.mean(precs), np.mean(recs)

for k_v in [5, 10, 20]:
    p, r = precision_recall_at_k(preds, k=k_v, threshold=4.0)
    print(f"Precision@{k_v}: {p:.4f}  Recall@{k_v}: {r:.4f}")

# 저장
os.makedirs("models", exist_ok=True)
artifact = {
    'model':        best_svd,
    'movies_df':    movies_df,
    'ratings_df':   ratings_df,
    'model_version':'v1.0',
    'test_rmse':    float(rmse_te),
    'test_mae':     float(mae_te),
    'n_factors':    gs.best_params['rmse']['n_factors'],
}
joblib.dump(artifact, "models/movielens_svd_v1.joblib", compress=3)
print("\n모델 저장: models/movielens_svd_v1.joblib")
