# Dockerfile
# PCA 고객 분석 FastAPI 서비스 컨테이너 이미지
FROM python:3.11-slim

# 작업 디렉터리
WORKDIR /app

# 시스템 패키지 설치 (psycopg2 빌드에 필요)
RUN apt-get update && apt-get install -y \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

# 의존성 먼저 복사 (레이어 캐시 활용)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 소스 복사
COPY . .

# 출력 디렉터리 생성
RUN mkdir -p outputs models

# 포트 노출
EXPOSE 8000

# 프로덕션 실행 (멀티 워커)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
