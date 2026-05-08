# ============================================================
# Gradient Boosting 잔차 학습 단계별 시뮬레이션
# ============================================================
import numpy as np
import matplotlib.pyplot as plt

print("=" * 55)
print("Gradient Boosting 잔차 학습 시뮬레이션")
print("=" * 55)

# 데이터 (아파트 가격 예시, 단위: 억원)
y_true = np.array([5.0, 3.0, 8.0, 2.0, 7.0])
learning_rate = 0.1

print(f"실제값  : {y_true}")

# Step 1: F0 = 평균
F0        = y_true.mean()
residuals = y_true - F0
print(f"\nStep 1  초기 예측 F₀ = {F0:.2f} (전체 평균)")
print(f"잔차 r₀ = {residuals}")

# Step 2~10: 잔차를 예측하는 트리 추가 (완벽 예측 가정)
F_current = F0
for step in range(1, 11):
    h_pred    = residuals                           # 잔차를 완벽히 예측
    F_current = F_current + learning_rate * h_pred
    residuals = y_true - F_current
    rmse      = np.sqrt(np.mean(residuals**2))
    print(f"Step {step:2d}  F_{step} 예측={F_current.round(3)}  RMSE={rmse:.4f}")

print(f"\n최종 예측: {F_current.round(4)}")
print(f"실제값   : {y_true}")
print(f"최종 RMSE: {np.sqrt(np.mean((y_true - F_current)**2)):.6f}")

# ── XGBoost/LightGBM 학습률 비교 ─────────────
print("\n" + "=" * 55)
print("학습률(η)에 따른 수렴 속도 비교")
print("=" * 55)

np.random.seed(42)
n = 200
X_syn = np.sort(np.random.uniform(0, 5, n)).reshape(-1, 1)
y_syn = np.sin(X_syn.ravel()) * 2 + np.random.normal(0, 0.3, n)

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

Xtr, Xte, ytr, yte = train_test_split(X_syn, y_syn, test_size=0.2, random_state=42)

configs = [(0.01, 500), (0.05, 300), (0.1, 200), (0.3, 100)]
print(f"{'학습률':>8} | {'n_estimators':>14} | {'Test RMSE':>12}")
print("-" * 42)
for lr, n_est in configs:
    m = GradientBoostingRegressor(learning_rate=lr, n_estimators=n_est,
                                   max_depth=3, random_state=42)
    m.fit(Xtr, ytr)
    rmse = np.sqrt(mean_squared_error(yte, m.predict(Xte)))
    print(f"{lr:>8.2f} | {n_est:>14} | {rmse:>12.4f}")

print("\n→ 학습률 낮을수록 더 많은 트리 필요하지만 일반화 우수")
