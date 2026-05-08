# ============================================================
# AdaBoost 동작 원리 시뮬레이션
# ============================================================
import numpy as np
import matplotlib.pyplot as plt

print("=" * 55)
print("AdaBoost 동작 원리 시뮬레이션")
print("=" * 55)

np.random.seed(42)
n_samples = 10

# 샘플 데이터 (이진 분류)
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
y = np.array([1, 1, 1,-1,-1,-1, 1, 1, 1,-1])  # +1/-1 레이블

# 초기 가중치 균등 설정
weights = np.ones(n_samples) / n_samples
print(f"초기 가중치: {weights.round(3)}")

def weak_learner_predict(X, threshold, direction):
    """가장 단순한 약한 학습기 (단일 임계값)"""
    pred = np.ones(len(X))
    if direction == "left":
        pred[X <= threshold] = -1
    else:
        pred[X > threshold]  = -1
    return pred

def find_best_stump(X, y, weights):
    """가중치 적용한 최적 단일 임계값 찾기"""
    best_err, best_thr, best_dir = 1.0, None, None
    for thr in np.unique(X):
        for direction in ["left", "right"]:
            pred = weak_learner_predict(X, thr, direction)
            err  = np.sum(weights[pred != y])
            if err < best_err:
                best_err, best_thr, best_dir = err, thr, direction
    return best_err, best_thr, best_dir

T = 5   # 부스팅 라운드 수
alphas, stumps = [], []

print(f"\n{'라운드':>6} | {'임계값':>8} | {'오류율':>8} | {'alpha':>8} | {'가중치 변화'}")
print("-" * 65)

for t in range(1, T+1):
    err, thr, direction = find_best_stump(X, y, weights)

    # alpha 계산 (이 학습기의 신뢰도)
    err = max(err, 1e-10)
    alpha = 0.5 * np.log((1 - err) / err)

    pred = weak_learner_predict(X, thr, direction)
    alphas.append(alpha)
    stumps.append((thr, direction))

    # 가중치 업데이트
    weights_new = weights * np.exp(-alpha * y * pred)
    weights_new /= weights_new.sum()

    wrong = (pred != y).sum()
    print(f"{t:>6} | {thr:>8.1f} | {err:>8.4f} | {alpha:>8.4f} | "
          f"오분류 {wrong}개, 가중치 최대={weights_new.max():.4f}")
    weights = weights_new

# 최종 예측
def final_predict(X, alphas, stumps):
    result = np.zeros(len(X))
    for alpha, (thr, direction) in zip(alphas, stumps):
        pred    = weak_learner_predict(X, thr, direction)
        result += alpha * pred
    return np.sign(result)

y_final = final_predict(X, alphas, stumps)
acc     = np.mean(y_final == y)
print(f"\n최종 앙상블 정확도: {acc*100:.1f}%")
print(f"예측: {y_final.astype(int)}")
print(f"실제: {y}")
