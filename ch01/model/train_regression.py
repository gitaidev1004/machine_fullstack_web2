import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ── 예시 데이터 (실제 사용 시 전처리된 데이터로 교체) ──
# from model.preprocess import split_data
# X_train_s, X_test_s, y_train, y_test = ...

# 모델 생성 및 학습
model = LinearRegression(fit_intercept=True)
# model.fit(X_train_s, y_train)

# 예측
# y_pred = model.predict(X_test_s)

# 성능 평가
# rmse = np.sqrt(mean_squared_error(y_test, y_pred))
# r2   = r2_score(y_test, y_pred)
# print(f'RMSE: {rmse:.4f}')
# print(f'R²  : {r2:.4f}')

# 학습된 파라미터 확인
# print(f'절편 β₀: {model.intercept_:.4f}')
# print(f'계수 β: {model.coef_}')

if __name__ == '__main__':
    # 간단한 더미 데이터로 동작 확인
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = make_regression(n_samples=200, n_features=3,
                            noise=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = LinearRegression(fit_intercept=True)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    print(f'RMSE: {rmse:.4f}')
    print(f'R²  : {r2:.4f}')
    print(f'절편 β₀: {model.intercept_:.4f}')
    print(f'계수 β: {model.coef_}')
