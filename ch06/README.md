# 제6장 소스 코드 — 연관 규칙 학습(Association Rule Learning) — 장바구니 분석

## 디렉토리 구조

```
Chapter6/
├── requirements.txt
├── README.md
├── sec1/                        # 6.1 개념 이해
│   ├── 01\_support\_confidence\_lift.py   # Support·Confidence·Lift 직접 계산
│   └── 02\_apriori\_property.py          # Apriori 반단조성 시뮬레이션
├── sec2/                        # 6.2 Python 실습 (mlxtend)
│   ├── 01\_apriori\_basic.py             # Apriori 기본 실습 + 규칙 생성
│   ├── 02\_fpgrowth\_vs\_apriori.py       # FP-Growth vs Apriori 속도 비교
│   └── 03\_rule\_visualization.py        # 규칙 시각화 (산점도 + 네트워크)
├── sec3/                        # 6.3 실전 데이터셋 (Online Retail)
│   ├── 01\_online\_retail\_eda.py         # Online Retail EDA + 전처리
│   └── 02\_rule\_mining.py               # FP-Growth 규칙 발굴 + 필터링
├── sec4/                        # 6.4 PostgreSQL 연동
│   ├── 01\_db\_connect.py
│   ├── 02\_insert\_data.py               # shop\_products/invoices/items/rules 테이블
│   └── 03\_db\_pipeline.py               # DB → FP-Growth + 규칙 DB 저장
└── sec5/                        # 6.5 FastAPI 서비스 (포트 8007)
    ├── app/
    │   ├── main.py
    │   ├── routers/recommend.py
    │   ├── schemas/shop.py
    │   ├── services/rule\_service.py
    │   └── templates/dashboard.html
    └── run\_server.sh
```

## 실행 방법

```bash
pip install -r requirements.txt

# 6.1 개념 실습
cd sec1 \&\& python 01\_support\_confidence\_lift.py

# 6.2 mlxtend 실습
cd sec2 \&\& python 01\_apriori\_basic.py \&\& python 02\_fpgrowth\_vs\_apriori.py

# 6.3 실전 데이터셋
cd sec3 \&\& python 01\_online\_retail\_eda.py \&\& python 02\_rule\_mining.py

# 6.4 PostgreSQL (Docker 먼저 실행)
docker run -d --name ml-postgres \\
  -e POSTGRES\_DB=company -e POSTGRES\_USER=mluser \\
  -e POSTGRES\_PASSWORD=mlpassword -p 5432:5432 postgres:16-alpine
cd sec4 \&\& python 02\_insert\_data.py \&\& python 03\_db\_pipeline.py

# 6.5 FastAPI
cd sec5 \&\& uvicorn app.main:app --reload --port 8007
# http://localhost:8007  /  http://localhost:8007/docs
```

