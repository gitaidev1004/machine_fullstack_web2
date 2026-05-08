import joblib
import json
import os
import numpy as np
from datetime import datetime

MODEL_DIR = 'model/saved'
os.makedirs(MODEL_DIR, exist_ok=True)


def save_model(model, scaler=None, r2: float = 0.0,
               rmse: float = 0.0, feature_names: list = None,
               model_type: str = 'Ridge', alpha: float = 1.0):
    """모델(+스케일러)을 버전 관리와 함께 저장"""
    # 기본 저장 (모델 + 스케일러 세트)
    joblib.dump(model, f'{MODEL_DIR}/model.joblib',  compress=3)
    if scaler is not None:
        joblib.dump(scaler, f'{MODEL_DIR}/scaler.joblib', compress=3)
    print('모델 저장 완료')

    # 버전 관리: 날짜 + 성능 지표 포함
    timestamp  = datetime.now().strftime('%Y%m%d_%H%M')
    model_name = f'{model_type.lower()}_r2{r2:.3f}_{timestamp}.joblib'
    joblib.dump(model, f'{MODEL_DIR}/{model_name}')

    # 메타데이터 함께 저장 (JSON)
    meta = {
        'model_type':  model_type,
        'alpha':       alpha,
        'rmse':        round(rmse, 4),
        'r2':          round(r2, 4),
        'features':    feature_names or [],
        'trained_at':  timestamp,
    }
    with open(f'{MODEL_DIR}/model_meta.json', 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f'버전 모델 저장: {model_name}')
    return model_name


def load_model(model_path: str = None, scaler_path: str = None):
    """저장된 모델 및 스케일러 로드"""
    model_path  = model_path  or f'{MODEL_DIR}/model.joblib'
    loaded_model  = joblib.load(model_path)

    loaded_scaler = None
    if scaler_path:
        loaded_scaler = joblib.load(scaler_path)
    elif os.path.exists(f'{MODEL_DIR}/scaler.joblib'):
        loaded_scaler = joblib.load(f'{MODEL_DIR}/scaler.joblib')

    return loaded_model, loaded_scaler


if __name__ == '__main__':
    # 간단한 동작 확인
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.datasets import make_regression

    X, y = make_regression(n_samples=100, n_features=8, random_state=42)
    scaler = StandardScaler()
    X_s    = scaler.fit_transform(X)
    model  = Ridge(alpha=1.0)
    model.fit(X_s, y)

    save_model(model, scaler, r2=0.95, rmse=12.3,
               feature_names=[f'f{i}' for i in range(8)])

    loaded_model, loaded_scaler = load_model()
    new_X   = np.array([[5.5, 20.0, 6.0, 1.2, 1500, 3.0, 37.5, -122.0]])
    new_X_s = loaded_scaler.transform(new_X)
    pred    = loaded_model.predict(new_X_s)
    print(f'예측 결과: {pred[0]:.4f}')
