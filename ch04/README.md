# 제4장 소스 코드 — 협업 필터링(Collaborative Filtering) 기반 추천 시스템

## 디렉토리 구조

```
Chapter4/
├── requirements.txt
├── README.md
├── sec1/                        # 4.1 개념 이해
│   ├── 01\_userbased\_cf.py              # User-Based CF 동작 원리 시뮬레이션
│   └── 02\_svd\_matrix\_factorization.py  # SVD 행렬 분해 SGD 직접 구현
├── sec2/                        # 4.2 Python 실습 (Surprise)
│   ├── 01\_surprise\_basic.py            # Surprise 7종 알고리즘 비교
│   ├── 02\_cosine\_similarity.py         # 코사인 유사도 User/Item 행렬 직접 구현
│   └── 03\_precision\_recall\_k.py        # Precision@K / Recall@K 평가
├── sec3/                        # 4.3 실전 데이터셋 (MovieLens)
│   ├── 01\_movielens\_eda.py             # EDA 4종 시각화
│   └── 02\_movielens\_model.py           # SVD GridSearch + 모델 저장
├── sec4/                        # 4.4 PostgreSQL 연동
│   ├── 01\_db\_connect.py
│   ├── 02\_insert\_data.py               # rec\_users/movies/ratings 더미 데이터
│   └── 03\_db\_pipeline.py               # DB → SVD + Hybrid 추천 + 모델 저장
└── sec5/                        # 4.5 FastAPI 서비스 (포트 8006)
    ├── app/
    │   ├── main.py
    │   ├── routers/recommend.py
    │   ├── schemas/rec.py
    │   ├── services/rec\_service.py
    │   └── templates/recommend.html
    └── run\_server.sh
```

## 실행 방법

```bash
pip install -r requirements.txt

# 4.1 개념 실습
cd sec1 \&\& python 01\_userbased\_cf.py

# 4.2 Surprise 실습
cd sec2 \&\& python 01\_surprise\_basic.py

# 4.3 MovieLens 실전
cd sec3 \&\& python 01\_movielens\_eda.py \&\& python 02\_movielens\_model.py

# 4.4 PostgreSQL (Docker 먼저 실행)
docker run -d --name ml-postgres \\
  -e POSTGRES\_DB=company -e POSTGRES\_USER=mluser \\
  -e POSTGRES\_PASSWORD=mlpassword -p 5432:5432 postgres:16-alpine
cd sec4 \&\& python 02\_insert\_data.py \&\& python 03\_db\_pipeline.py

# 4.5 FastAPI
cd sec5 \&\& uvicorn app.main:app --reload --port 8006
# http://localhost:8006  /  http://localhost:8006/docs
```

