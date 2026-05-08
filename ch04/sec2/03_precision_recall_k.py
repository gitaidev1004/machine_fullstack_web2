# ============================================================
# Precision@K / Recall@K 평가 구현
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split

np.random.seed(42)
rng = np.random.RandomState(42)

n_users, n_movies = 100, 50
df_r = pd.DataFrame({
    'user_id':  rng.randint(1, n_users+1, 800),
    'movie_id': rng.randint(1, n_movies+1, 800),
    'rating':   rng.choice([1,2,3,4,5], 800, p=[0.05,0.10,0.20,0.35,0.30])
}).drop_duplicates(['user_id','movie_id'])

reader  = Reader(rating_scale=(1,5))
dataset = Dataset.load_from_df(df_r[['user_id','movie_id','rating']], reader)
trainset, testset = train_test_split(dataset, test_size=0.2, random_state=42)

svd = SVD(n_factors=50, n_epochs=30, lr_all=0.005, reg_all=0.02, random_state=42)
svd.fit(trainset)
predictions = svd.test(testset)

rmse = accuracy.rmse(predictions, verbose=False)
mae  = accuracy.mae(predictions,  verbose=False)
print(f"RMSE: {rmse:.4f}  MAE: {mae:.4f}")

# Precision@K, Recall@K 계산
def precision_recall_at_k(predictions, k=10, threshold=3.5):
    user_preds = defaultdict(list)
    for pred in predictions:
        user_preds[pred.uid].append(pred)

    precisions, recalls = [], []
    for uid, upreds in user_preds.items():
        upreds.sort(key=lambda x: -x.est)
        top_k = upreds[:k]
        n_rel_top  = sum(1 for p in top_k   if p.r_ui >= threshold)
        n_rel_total= sum(1 for p in upreds  if p.r_ui >= threshold)
        precisions.append(n_rel_top / k)
        if n_rel_total > 0:
            recalls.append(n_rel_top / n_rel_total)

    return np.mean(precisions), np.mean(recalls)

print(f"\n{'K':>4} | {'Precision@K':>12} | {'Recall@K':>10} | {'F1@K':>8}")
print("-" * 42)
ks = [5, 10, 15, 20]
for k_val in ks:
    p, r = precision_recall_at_k(predictions, k=k_val, threshold=3.5)
    f1 = 2*p*r/(p+r) if (p+r) > 0 else 0
    print(f"{k_val:>4} | {p:>12.4f} | {r:>10.4f} | {f1:>8.4f}")

# Precision-Recall Trade-off 시각화
k_range = range(1, 31)
precs, recs = [], []
for k_val in k_range:
    p, r = precision_recall_at_k(predictions, k=k_val, threshold=3.5)
    precs.append(p); recs.append(r)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(k_range), precs, 'o-', color="#004D40", lw=2, label="Precision@K")
axes[0].plot(list(k_range), recs,  's-', color="#00897B", lw=2, label="Recall@K")
axes[0].set_xlabel("K"); axes[0].set_ylabel("점수")
axes[0].set_title("K에 따른 Precision·Recall 변화")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(recs, precs, 'o-', color="#004D40", lw=2)
for i, k_v in enumerate(k_range):
    if k_v in ks: axes[1].annotate(f"K={k_v}", (recs[i], precs[i]),
                                    fontsize=8, ha='left')
axes[1].set_xlabel("Recall@K"); axes[1].set_ylabel("Precision@K")
axes[1].set_title("Precision-Recall Curve"); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("precision_recall_k.png", dpi=150)
plt.show()
