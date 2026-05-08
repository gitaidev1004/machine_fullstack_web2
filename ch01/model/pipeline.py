import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.datasets import make_regression
import numpy as np

# ── 파이프라인 생성: 스케일링 → Ridge 회귀 ─────────────
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model',  Ridge()),
])

# ── 하이퍼파라미터 탐색 ────────────────────────────────
param_grid = {'model__alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}


def build_and_tune(X_train, y_train, X_test, y_test,
                   save_path: str = 'model/saved/best_pipeline.joblib'):
    """GridSearchCV로 최적 파이프라인 탐색 후 저장"""
    grid = GridSearchCV(pipe, param_grid, cv=5,
                        scoring='neg_root_mean_squared_error',
                        n_jobs=-1)
    grid.fit(X_train, y_train)

    print(f'최적 alpha: {grid.best_params_}')
    print(f'최적 CV RMSE: {-grid.best_score_:.4f}')

    best_pipe = grid.best_estimator_
    y_pred    = best_pipe.predict(X_test)

    from model.evaluate import evaluate_regression
    evaluate_regression(y_test, y_pred)

    joblib.dump(best_pipe, save_path)
    print(f'파이프라인 저장: {save_path}')
    return best_pipe


if __name__ == '__main__':
    X, y = make_regression(n_samples=300, n_features=5,
                            noise=15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    best = build_and_tune(X_train, y_train, X_test, y_test)
