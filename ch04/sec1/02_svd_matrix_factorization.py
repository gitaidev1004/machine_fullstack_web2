# ============================================================
#  SVD 행렬 분해 SGD 직접 구현
# ============================================================
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# 사용자-영화 평점 행렬 (0=미평가)
R = np.array([
    [5, 3, 0, 1],
    [4, 0, 0, 1],
    [1, 1, 0, 5],
    [1, 0, 0, 4],
    [0, 1, 5, 4],
], dtype=float)

n_users, n_items = R.shape
k   = 2      # 잠재 요인 수
lr  = 0.01   # 학습률
reg = 0.02   # 정규화

# 초기화
P   = np.random.normal(0, 0.1, (n_users, k))   # 사용자 잠재 요인
Q   = np.random.normal(0, 0.1, (n_items, k))   # 아이템 잠재 요인
b_u = np.zeros(n_users)
b_i = np.zeros(n_items)
mu  = R[R > 0].mean()

print(f"평점 행렬 크기: {R.shape}  평균 평점: {mu:.3f}")
print(f"잠재 요인 수(k): {k}")

losses = []
for epoch in range(200):
    total_loss = 0.0
    for u in range(n_users):
        for i in range(n_items):
            if R[u, i] > 0:
                pred  = mu + b_u[u] + b_i[i] + P[u] @ Q[i]
                err   = R[u, i] - pred
                total_loss += err ** 2
                b_u[u] += lr * (err - reg * b_u[u])
                b_i[i] += lr * (err - reg * b_i[i])
                P[u]   += lr * (err * Q[i] - reg * P[u])
                Q[i]   += lr * (err * P[u] - reg * Q[i])
    losses.append(total_loss)
    if epoch % 40 == 0:
        print(f"Epoch {epoch:3d}: Loss = {total_loss:.4f}")

# 전체 예측 행렬
R_pred = mu + b_u[:, None] + b_i[None, :] + P @ Q.T

print(f"\n원본 평점 (0=미평가):\n{R}")
print(f"\n예측 평점:\n{R_pred.round(2)}")
print(f"\n→ 0이었던 위치에 예측값이 채워짐 (추천 근거)")

# 손실 수렴 곡선
plt.figure(figsize=(7, 3))
plt.plot(losses, color="#004D40", lw=2)
plt.xlabel("Epoch"); plt.ylabel("총 손실 (SSE)")
plt.title("SVD SGD 학습 — 손실 수렴 곡선")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("svd_loss.png", dpi=150)
plt.show()
print("\n그래프 저장: svd_loss.png")
