import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (LabelEncoder, OneHotEncoder,
                                   StandardScaler, MinMaxScaler)
from sklearn.model_selection import train_test_split

# ── 결측치 처리 ─────────────────────────────────────────

# 평균값으로 결측치 대체
# imputer = SimpleImputer(strategy='mean')
# X_train_imp = imputer.fit_transform(X_train)
# X_test_imp  = imputer.transform(X_test)   # transform만

# KNN 기반 대체 (이웃 5개 참고)
# knn_imp = KNNImputer(n_neighbors=5)
# X_knn = knn_imp.fit_transform(X_train)


# ── 범주형 데이터 인코딩 ────────────────────────────────

def encode_example(df: pd.DataFrame) -> pd.DataFrame:
    """Label Encoding / One-Hot Encoding 예시"""
    df = df.copy()

    # Label Encoding (순서 있는 범주: 중·고·대학원)
    if 'grade' in df.columns:
        le = LabelEncoder()
        df['grade_enc'] = le.fit_transform(df['grade'])

    # One-Hot Encoding (순서 없는 범주: 서울·부산·대구)
    if 'city' in df.columns:
        df = pd.get_dummies(df, columns=['city'], drop_first=True)

    return df


# scikit-learn OneHotEncoder (파이프라인 통합 시 권장)
# ohe = OneHotEncoder(sparse_output=False, drop='first')
# city_encoded = ohe.fit_transform(df[['city']])
# print(ohe.get_feature_names_out(['city']))


# ── 수치 데이터 스케일링 ────────────────────────────────

# StandardScaler: 훈련 데이터로 fit, 테스트는 transform만
# scaler = StandardScaler()
# X_train_s = scaler.fit_transform(X_train)  # fit + transform
# X_test_s  = scaler.transform(X_test)       # transform only

# MinMaxScaler
# mm = MinMaxScaler(feature_range=(0, 1))
# X_mm = mm.fit_transform(X_train)


# ── 학습용 / 테스트용 데이터 분리 ──────────────────────

def split_data(X, y, test_size=0.2, random_state=42, stratify=None):
    """데이터 분할 유틸"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    print(f'훈련: {X_train.shape}, 테스트: {X_test.shape}')
    return X_train, X_test, y_train, y_test
