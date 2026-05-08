# ============================================================
#  코사인 유사도 User/Item 행렬 직접 구현
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

np.random.seed(42)
rng = np.random.RandomState(42)

n_users, n_movies = 100, 50
users   = rng.randint(1, n_users+1, 800)
movies  = rng.randint(1, n_movies+1, 800)
ratings = rng.choice([1,2,3,4,5], 800, p=[0.05,0.10,0.20,0.35,0.30])
df_r    = pd.DataFrame({'user_id':users,'movie_id':movies,'rating':ratings}
                       ).drop_duplicates(['user_id','movie_id'])

# User-Item 피벗 행렬
rating_matrix = df_r.pivot_table(index='user_id', columns='movie_id',
                                   values='rating', fill_value=0)
print(f"평점 행렬: {rating_matrix.shape}")
print(f"밀도: {(rating_matrix>0).sum().sum() / rating_matrix.size * 100:.1f}%")

# 사용자 간 코사인 유사도
user_sim = pd.DataFrame(
    cosine_similarity(rating_matrix),
    index=rating_matrix.index, columns=rating_matrix.index
)
# 아이템 간 코사인 유사도
item_sim = pd.DataFrame(
    cosine_similarity(rating_matrix.T),
    index=rating_matrix.columns, columns=rating_matrix.columns
)

# 사용자 1과 유사 사용자 Top-5
top5_users = user_sim[1].drop(1).sort_values(ascending=False).head(5)
print("\n사용자 1과 유사 사용자 Top-5:")
for uid, sim in top5_users.items():
    print(f"  사용자 {uid:3d}: 유사도 {sim:.4f}")

# 영화 1과 유사 영화 Top-5
top5_movies = item_sim[1].drop(1).sort_values(ascending=False).head(5)
print("\n영화 1과 유사 영화 Top-5:")
for mid, sim in top5_movies.items():
    print(f"  영화 {mid:3d}: 유사도 {sim:.4f}")

# 히트맵 (상위 20명)
top_users = user_sim.index[:20]
plt.figure(figsize=(9, 7))
sns.heatmap(user_sim.loc[top_users, top_users], cmap="YlOrRd",
            vmin=0, vmax=1, annot=False, fmt=".2f")
plt.title("사용자 간 코사인 유사도 히트맵 (상위 20명)")
plt.tight_layout()
plt.savefig("user_similarity_heatmap.png", dpi=150)
plt.show()
print("\n그래프 저장: user_similarity_heatmap.png")
