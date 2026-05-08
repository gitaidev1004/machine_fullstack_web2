# 2장 나이브 베이즈(Naive Bayes) 확률 기반 분류 시스템

AI 머신러닝 풀 스택 웹 서비스 개발 — 2장 실습 소스 코드 전체 모음

---

## 📂 프로젝트 구조

```
ch2_naive_bayes/
├── data/
│   └── raw/                    # 원본 데이터 (SMS Spam Collection CSV)
├── notebooks/                  # 실습 스크립트 (순서대로 실행)
│   ├── 01_gaussiannb_iris.py       # 2.2 GaussianNB 기초 실습
│   ├── 02_gaussiannb_scratch.py    # 2.1 심화 — NumPy로 직접 구현
│   ├── 03_bayes_manual.py          # 2.1 심화 — 수동 베이즈 계산
│   ├── 04_nb_comparison.py         # 2.2 GaussianNB vs MultinomialNB 비교
│   ├── 05_bernoulli_nb.py          # 2.2 심화 — BernoulliNB 실습
│   ├── 06_model_comparison.py      # 2.2 심화 — 세 모델 시각화 비교
│   ├── 07_cross_validation.py      # 2.3 심화 — K-Fold 교차 검증
│   ├── 08_roc_analysis.py          # 2.3 심화 — ROC 곡선 & AUC
│   └── 09_class_imbalance.py       # 2.4 심화 — 클래스 불균형 처리
├── model/
│   ├── text_preprocessor.py        # 텍스트 전처리 모듈
│   ├── spam_classifier.py          # 스팸 분류 모델 학습 & 저장
│   └── saved/                      # 학습된 모델 파일 저장 위치
├── db/
│   ├── connection.py               # DB 연결 컨텍스트 매니저
│   ├── message_store.py            # 분류 결과 CRUD & 통계 쿼리
│   └── schema.sql                  # 테이블 DDL & 뷰 생성
├── service/
│   ├── batch_classify.py           # 배치 분류 & DB 저장
│   └── online_learner.py           # 온라인 학습 (partial_fit)
├── api/
│   ├── main.py                     # FastAPI 앱 진입점
│   ├── routers/
│   │   ├── classify.py             # /predict, /batch, /stats 라우터
│   │   └── monitor.py              # /monitor 성능 모니터링 라우터
│   ├── schemas/
│   │   └── message.py              # Pydantic 입출력 스키마
│   ├── services/
│   │   └── spam_service.py         # 예측 서비스 레이어
│   └── templates/
│       └── index.html              # Bootstrap 웹 UI
├── static/
│   └── style.css                   # 추가 CSS
├── .env.example                    # 환경 변수 템플릿
├── requirements.txt
└── README.md
```

---

## 🚀 빠른 시작

### 1. 가상환경 생성 및 패키지 설치

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
# .env 파일을 열어 DB 접속 정보 수정
```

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

### 4. DB 테이블 생성

```bash
docker exec -i ml-postgres psql -U mluser -d mldb < db/schema.sql
```

### 5. 데이터 다운로드

SMS Spam Collection 데이터셋을 아래 경로에 저장합니다:
- 출처: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
- 저장 위치: `data/raw/sms_spam.csv`

### 6. 모델 학습

```bash
python model/spam_classifier.py
```

### 7. FastAPI 서버 실행

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 8. 서비스 접속

| 주소 | 설명 |
|------|------|
| http://localhost:8000 | 웹 UI |
| http://localhost:8000/docs | Swagger API 문서 |
| http://localhost:8000/redoc | ReDoc API 문서 |

---

## 📊 실습 순서

1. `notebooks/01_gaussiannb_iris.py` — GaussianNB 기초
2. `notebooks/02_gaussiannb_scratch.py` — 직접 구현
3. `model/spam_classifier.py` — 스팸 모델 학습
4. `db/schema.sql` → `db/connection.py` → `db/message_store.py` — DB 연동
5. `api/main.py` — FastAPI 서비스 실행
