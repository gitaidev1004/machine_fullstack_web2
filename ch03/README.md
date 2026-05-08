# 3장 주성분 분석 (PCA) — 소스 코드

AI 머신러닝 풀 스택 웹 서비스 개발 교재 **3장** 실습 코드 전체 모음입니다.

---

## 📁 프로젝트 구조

```
ch03_pca_project/
├── ch03/                          # 실습 스크립트
│   ├── 01_pca_basics.py           # PCA 기초: 표준화, PCA, Scree Plot, 2D/3D 시각화
│   ├── 02_pca_comparison.py       # PCA 전/후 모델 성능 비교
│   ├── 03_customer_pca.py         # 실전: 고객 데이터 PCA + K-Means + 이상치 탐지
│   ├── 04_db_pipeline.py          # PostgreSQL 연동 파이프라인
│   ├── 05_incremental_pca_demo.py # IncrementalPCA 대용량 처리 시연
│   ├── 06_anomaly_detection_advanced.py  # 이상치 탐지 심화
│   ├── 07_pca_vs_tsne.py          # 연습문제 3번: PCA vs t-SNE 비교
│   ├── 08_scaler_comparison.py    # 연습문제 2번: 스케일러 비교
│   └── customer_data_generator.py # 고객 데이터 생성 공통 모듈
│
├── sql/
│   └── create_tables.sql          # PostgreSQL 테이블 DDL
│
├── app/                           # FastAPI 웹 서비스
│   ├── main.py                    # 앱 진입점
│   ├── routers/
│   │   ├── analysis.py            # PCA 분석 API 라우터
│   │   └── dashboard.py           # 대시보드 API 라우터
│   ├── schemas/
│   │   └── customer.py            # Pydantic 스키마
│   ├── services/
│   │   ├── pca_service.py         # PCA 변환 서비스 레이어
│   │   └── db_service.py          # DB 조회 서비스 레이어
│   └── templates/
│       ├── base.html              # 기본 레이아웃 템플릿
│       └── dashboard.html         # 인터랙티브 대시보드 UI
│
├── static/
│   └── js/
│       └── dashboard.js           # 프론트엔드 유틸리티 JS
│
├── models/                        # 학습된 모델 저장 디렉터리 (자동 생성)
├── outputs/                       # 시각화 이미지 출력 (자동 생성)
├── requirements.txt               # Python 의존성
├── .env.example                   # 환경 변수 예시
├── Dockerfile                     # Docker 이미지 설정
└── docker-compose.yml             # Docker Compose 설정
```

---

## ⚡ 빠른 시작

### 1. 가상환경 생성 및 패키지 설치

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 실습 스크립트 순서대로 실행

```bash
# 3.2절: PCA 기초 실습
python ch03/01_pca_basics.py

# 3.2절: PCA 전후 성능 비교
python ch03/02_pca_comparison.py

# 3.3절: 고객 데이터 PCA 분석 (모델 저장됨)
python ch03/03_customer_pca.py

# 3.2절 심화: IncrementalPCA 비교
python ch03/05_incremental_pca_demo.py

# 3.3절 심화: 이상치 탐지 고급
python ch03/06_anomaly_detection_advanced.py

# 연습문제 풀이
python ch03/07_pca_vs_tsne.py
python ch03/08_scaler_comparison.py
```

---

## 🐘 PostgreSQL 연동 (3.4절)

### Docker로 PostgreSQL 실행

```bash
# PostgreSQL 컨테이너 실행
docker run -d \
  --name pca-postgres \
  -e POSTGRES_DB=analytics \
  -e POSTGRES_USER=datauser \
  -e POSTGRES_PASSWORD=datapass \
  -p 5432:5432 \
  postgres:16-alpine

# 테이블 생성
docker exec -i pca-postgres psql -U datauser -d analytics < sql/create_tables.sql

# 환경 변수 설정
cp .env.example .env
```

### DB 파이프라인 실행

```bash
# 03_customer_pca.py 먼저 실행하여 모델 생성 후
python ch03/04_db_pipeline.py
```

---

## 🚀 FastAPI 서비스 실행 (3.5절)

### 사전 조건
- `ch03/03_customer_pca.py` 실행 완료 (models/ 디렉터리에 모델 파일 생성됨)

```bash
# 개발 모드 (자동 재시작)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 접속
# 대시보드:   http://localhost:8000/
# API 문서:   http://localhost:8000/docs
# ReDoc:      http://localhost:8000/redoc
```

### API 테스트 (curl)

```bash
curl -X POST "http://localhost:8000/api/v1/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "total_amount": 350000,
    "purchase_count": 12,
    "avg_amount": 29167,
    "recency_days": 8,
    "max_single": 89000,
    "visit_count": 25,
    "avg_duration": 18.5,
    "click_count": 72,
    "cart_add": 14,
    "review_count": 5,
    "age": 32.0,
    "tenure_months": 24.0
  }'
```

---

## 🐳 Docker Compose로 전체 실행

```bash
# 전체 서비스 실행 (PostgreSQL + FastAPI)
docker-compose up -d

# 로그 확인
docker-compose logs -f api

# 종료
docker-compose down
```

---

## 📊 API 엔드포인트 요약

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET`  | `/` | 대시보드 웹 UI |
| `POST` | `/api/v1/analyze` | 고객 데이터 PCA 변환 및 세그먼트 분류 |
| `GET`  | `/api/v1/model-info` | PCA 모델 메타 정보 조회 |
| `GET`  | `/api/v1/cluster-profile` | 클러스터별 고객 프로파일 |
| `GET`  | `/api/v1/anomalies` | 이상치 고객 목록 |
| `GET`  | `/api/v1/dashboard/stats` | 대시보드 집계 통계 |
| `GET`  | `/docs` | Swagger UI |
| `GET`  | `/redoc` | ReDoc |

---

## 📦 주요 라이브러리 버전

| 라이브러리 | 버전 | 용도 |
|-----------|------|------|
| scikit-learn | ≥ 1.4.0 | PCA, K-Means, 전처리 |
| numpy | ≥ 1.26.0 | 수치 연산 |
| pandas | ≥ 2.2.0 | 데이터 처리 |
| matplotlib | ≥ 3.8.0 | 시각화 |
| seaborn | ≥ 0.13.0 | 통계 시각화 |
| plotly | ≥ 5.18.0 | 인터랙티브 시각화 |
| fastapi | ≥ 0.110.0 | 웹 API 서버 |
| uvicorn | ≥ 0.27.0 | ASGI 서버 |
| psycopg2-binary | ≥ 2.9.9 | PostgreSQL 연결 |
| joblib | ≥ 1.3.0 | 모델 직렬화 |

---

## 💡 학습 순서 가이드

```
3.1 개념 이해 (교재 읽기)
    ↓
3.2 01_pca_basics.py → 02_pca_comparison.py
    ↓
3.3 03_customer_pca.py → 06_anomaly_detection_advanced.py
    ↓
3.4 PostgreSQL 설치 → create_tables.sql → 04_db_pipeline.py
    ↓
3.5 uvicorn 실행 → 브라우저에서 대시보드 확인
    ↓
연습문제 07_pca_vs_tsne.py → 08_scaler_comparison.py
```
