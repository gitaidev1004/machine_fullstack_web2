# ============================================================
# MovieLens EDA 4종 시각화
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)
rng = np.random.RandomState(42)

GENRES = ['Action','Adventure','Animation','Comedy','Crime',
          'Drama','Fantasy','Horror','Romance','Sci-Fi','Thriller']

def random_genres(n=None):
    n = n or rng.randint(1, 4)
    return '|'.join(rng.choice(GENRES, n, replace=False))

n_movies, n_users = 1682, 943

movies_df = pd.DataFrame({
    'movie_id': range(1, n_movies+1),
    'title':    [f'영화_{i:04d}' for i in range(1, n_movies+1)],
    'year':     rng.randint(1970, 2024, n_movies),
    'genres':   [random_genres() for _ in range(n_movies)],
})

users_df = pd.DataFrame({
    'user_id':    range(1, n_users+1),
    'age':        rng.randint(15, 70, n_users),
    'gender':     rng.choice(['M','F'], n_users, p=[0.55,0.45]),
    'occupation': rng.choice(['student','programmer','educator','scientist'], n_users),
})

# Long-Tail 인기 분포
movie_probs = np.exp(-np.arange(n_movies) * 0.003)
movie_probs /= movie_probs.sum()

n_ratings = 100000
r_users   = rng.randint(1, n_users+1, n_ratings)
r_movies  = rng.choice(n_movies, n_ratings, p=movie_probs) + 1
r_ratings = rng.choice([1,2,3,4,5], n_ratings, p=[0.05,0.10,0.20,0.40,0.25])

ratings_df = pd.DataFrame({'user_id':r_users,'movie_id':r_movies,'rating':r_ratings}
                           ).drop_duplicates(['user_id','movie_id']).reset_index(drop=True)
print(f"평점 수: {len(ratings_df):,}건  밀도: {len(ratings_df)/(n_users*n_movies)*100:.2f}%")
print(f"평점 분포:\n{ratings_df.rating.value_counts().sort_index()}")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("MovieLens 데이터 EDA", fontsize=13)

# 평점 분포
rc = ratings_df.rating.value_counts().sort_index()
axes[0,0].bar(rc.index, rc.values, color=['#E0F2F1','#80CBC4','#26A69A','#00897B','#004D40'],
               edgecolor='white')
axes[0,0].set_title("전체 평점 분포"); axes[0,0].set_xlabel("평점"); axes[0,0].grid(True,alpha=0.3,axis='y')

# 사용자별 평가 수 (Long-Tail)
uc = ratings_df.groupby('user_id').size()
axes[0,1].hist(uc, bins=40, color='#00897B', alpha=0.8, edgecolor='white')
axes[0,1].axvline(uc.mean(), color='red', linestyle='--', label=f'평균:{uc.mean():.1f}')
axes[0,1].set_title("사용자별 평가 수"); axes[0,1].set_xlabel("평가 수"); axes[0,1].legend()
axes[0,1].grid(True, alpha=0.3)

# 영화별 평가 수 (Long-Tail 더 심함)
mc = ratings_df.groupby('movie_id').size()
axes[1,0].hist(mc, bins=50, color='#004D40', alpha=0.8, edgecolor='white')
axes[1,0].set_title(f"영화별 평가 수 (중앙값:{mc.median():.0f})")
axes[1,0].set_xlabel("평가 수"); axes[1,0].grid(True, alpha=0.3)

# 장르별 평균 평점
genre_ratings = []
for _, row in movies_df.merge(ratings_df, on='movie_id').iterrows():
    for g in row['genres'].split('|'):
        genre_ratings.append({'genre': g, 'rating': row['rating']})
gdf = pd.DataFrame(genre_ratings)
gavg = gdf.groupby('genre')['rating'].mean().sort_values(ascending=True)
axes[1,1].barh(gavg.index, gavg.values, color='#00897B', alpha=0.85)
axes[1,1].axvline(gavg.mean(), color='red', linestyle='--')
axes[1,1].set_title("장르별 평균 평점"); axes[1,1].set_xlabel("평균 평점")
axes[1,1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig("movielens_eda.png", dpi=150)
plt.show()
print("\nEDA 저장: movielens_eda.png")
