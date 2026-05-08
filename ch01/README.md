# ML Fullstack — 1장 실습 프로젝트

머신러닝 개발 환경 구축부터 FastAPI 웹 서비스 배포까지 전 과정을 담은 실습 코드입니다.

---

## 디렉토리 구조

```
ml-fullstack/
  ├── data/
  │   ├── raw/              # 원본 데이터 (수정 금지)
  │   └── processed/        # 전처리된 데이터
  ├── notebooks/
  │   └── 01_eda.py         # EDA 실습 스크립트
  ├── model/
  │   ├── preprocess.py     # 전처리 유틸
  │   ├── train_regression.py
  │   ├── train_classification.py
  │   ├── train_student.py  # 통합 미니 프로젝트 학습
  │   ├── evaluate.py       # 평가 지표
  │   ├── save_load.py      # 모델 저장/로드
  │   ├── pipeline.py       # scikit-learn Pipeline + GridSearchCV
  │   └── saved/            # 학습된 모델 파일 (자동 생성)
  ├── api/
  │   ├── main.py           # FastAPI 진입점
  │   └── routers/
  │       ├── predict.py          # 일반 예측 API
  │       └── student_predict.py  # 학생 합격 예측 API
  ├── service/
  │   └── predict_service.py  # DB 연동 배치 예측
  ├── db/
  │   ├── connection.py     # DB 연결 관리
  │   ├── load_csv.py       # CSV → DB 적재
  │   └── schema.sql        # 테이블 DDL
  ├── .env                  # 환경 변수 (DB 접속 정보)
  ├── .gitignore
  ├── requirements.txt
  └── README.md
```

---

## 빠른 시작

### 1. 가상환경 생성 및 패키지 설치

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 환경 변수 설정

`.env` 파일을 열어 DB 접속 정보를 확인하고 필요에 맞게 수정합니다.

### 3. PostgreSQL 실행 (Docker)

```bash
docker run -d \
  --name ml-postgres \
  -e POSTGRES_DB=mldb \
  -e POSTGRES_USER=mluser \
  -e POSTGRES_PASSWORD=mlpassword \
  -p 5432:5432 \
  postgres:16-alpine
```

DB 스키마 적용:

```bash
docker exec -i ml-postgres psql -U mluser -d mldb < db/schema.sql
```

### 4. 학생 합격 예측 모델 학습

```bash
python model/train_student.py
```

> CSV 파일이 없으면 더미 데이터를 자동으로 생성합니다.

### 5. FastAPI 서버 실행

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- Swagger UI: http://localhost:8000/docs
- 헬스 체크: http://localhost:8000/api/v1/health

### 6. 예측 API 테스트

```bash
# 합격 가능성 높은 학생
curl -X POST http://localhost:8000/api/v1/student/predict \
  -H 'Content-Type: application/json' \
  -d '{"score": 88, "attendance": 95, "extra_activity": 3}'

# 불합격 가능성 높은 학생
curl -X POST http://localhost:8000/api/v1/student/predict \
  -H 'Content-Type: application/json' \
  -d '{"score": 42, "attendance": 60, "extra_activity": 0}'
```

---

## 절별 실행 순서

| 절 | 파일 | 명령 |
|---|---|---|
| 1.2 DB 연결 테스트 | `db/connection.py` | `python db/connection.py` |
| 1.3 EDA | `notebooks/01_eda.py` | `python notebooks/01_eda.py` |
| 1.3 회귀 모델 | `model/train_regression.py` | `python model/train_regression.py` |
| 1.3 분류 모델 | `model/train_classification.py` | `python model/train_classification.py` |
| 1.3 파이프라인 | `model/pipeline.py` | `python model/pipeline.py` |
| 1.4 통합 프로젝트 학습 | `model/train_student.py` | `python model/train_student.py` |
| 1.4 웹 서비스 | `api/main.py` | `uvicorn api.main:app --reload` |
