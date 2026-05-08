"""
통합 미니 프로젝트: 학생 합격 예측 모델 학습
----------------------------------------------
데이터:  data/raw/student_data.csv
         컬럼: score, attendance, extra_activity, passed
모델:    LogisticRegression (파이프라인)
저장:    model/saved/student_pipe.joblib
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib


def create_dummy_data(save_path: str = 'data/raw/student_data.csv'):
    """실습용 더미 데이터 생성 (실제 CSV가 없을 때 사용)"""
    np.random.seed(42)
    n = 300
    score          = np.random.normal(70, 15, n).clip(0, 100)
    attendance     = np.random.normal(80, 12, n).clip(0, 100)
    extra_activity = np.random.randint(0, 11, n)
    # 합격 기준: 점수·출석·과외 활동의 가중 합이 임계값 초과
    logit  = -8 + 0.07 * score + 0.04 * attendance + 0.3 * extra_activity
    prob   = 1 / (1 + np.exp(-logit))
    passed = (np.random.rand(n) < prob).astype(int)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df = pd.DataFrame({
        'score': score.round(1),
        'attendance': attendance.round(1),
        'extra_activity': extra_activity,
        'passed': passed,
    })
    df.to_csv(save_path, index=False)
    print(f'더미 데이터 생성: {save_path}  ({n}행, 합격률={passed.mean():.1%})')
    return df


def train(csv_path: str = 'data/raw/student_data.csv',
          model_path: str = 'model/saved/student_pipe.joblib'):
    # 1. 데이터 로드 (없으면 더미 생성)
    if not os.path.exists(csv_path):
        print('CSV 파일 없음 → 더미 데이터 생성')
        df = create_dummy_data(csv_path)
    else:
        df = pd.read_csv(csv_path)

    X = df[['score', 'attendance', 'extra_activity']].values
    y = df['passed'].values

    # 2. 데이터 분할
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # 3. 파이프라인 (스케일링 + 분류)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(X_tr, y_tr)

    # 4. 평가
    y_pred = pipe.predict(X_te)
    print(classification_report(y_te, y_pred,
          target_names=['불합격', '합격']))

    # 5. 저장
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipe, model_path)
    print(f'학생 합격 예측 모델 저장 완료 → {model_path}')
    return pipe


if __name__ == '__main__':
    train()
