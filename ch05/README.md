# 제5장 소스 코드 — XGBoost/LightGBM 기반 Gradient Boosting 시스템

## 디렉토리 구조

```
Chapter5/
├── requirements.txt
├── README.md
├── sec1/                        # 5.1 개념 이해
│   ├── 01\_adaboost\_simulation.py       # AdaBoost 가중치 업데이트 시뮬레이션
│   └── 02\_gradient\_boosting\_residual.py # 잔차 학습 단계별 시뮬레이션
├── sec2/                        # 5.2 Python 실습
│   ├── 01\_xgb\_classifier.py            # XGBoostClassifier + Early Stopping
│   ├── 02\_lgbm\_classifier.py           # LightGBM + 속도 비교
│   ├── 03\_feature\_importance.py        # Feature Importance 3종 (weight/gain/cover)
│   └── 04\_gridsearch\_random.py         # GridSearchCV + RandomizedSearchCV
├── sec3/                        # 5.3 실전 데이터셋
│   ├── 01\_house\_prices.py              # House Prices 회귀 (로그변환·특성공학)
│   └── 02\_santander.py                 # Santander 불균형 분류
├── sec4/                        # 5.4 PostgreSQL 연동
│   ├── 01\_db\_connect.py
│   ├── 02\_insert\_data.py               # 고객 구매 예측 더미 데이터
│   └── 03\_db\_pipeline.py               # DB → LightGBM + Optuna 튜닝
└── sec5/                        # 5.5 FastAPI 서비스 (포트 8005)
    ├── app/
    │   ├── main.py
    │   ├── routers/predict.py
    │   ├── schemas/customer.py
    │   ├── services/ml\_service.py
    │   ├── services/viz\_service.py
    │   └── templates/dashboard.html
    └── run\_server.sh
```

## 실행 방법

```bash
pip install -r requirements.txt

# 5.1 개념 실습
cd sec1 \&\& python 01\_adaboost\_simulation.py

# 5.2 Python 실습
cd sec2 \&\& python 01\_xgb\_classifier.py

# 5.3 실전 데이터셋
cd sec3 \&\& python 01\_house\_prices.py

# 5.4 PostgreSQL (Docker 먼저 실행)
docker run -d --name ml-postgres \\
  -e POSTGRES\_DB=company -e POSTGRES\_USER=mluser \\
  -e POSTGRES\_PASSWORD=mlpassword -p 5432:5432 postgres:16-alpine
cd sec4 \&\& python 02\_insert\_data.py \&\& python 03\_db\_pipeline.py

# 5.5 FastAPI
cd sec5 \&\& uvicorn app.main:app --reload --port 8005
# http://localhost:8005  /  http://localhost:8005/docs
```

