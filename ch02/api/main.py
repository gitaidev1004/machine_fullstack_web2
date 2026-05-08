"""
api/main.py
FastAPI 앱 진입점

실행 방법:
  개발 모드: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
  운영 모드: uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4

접속 주소:
  웹 UI       : http://localhost:8000
  Swagger UI  : http://localhost:8000/docs
  ReDoc       : http://localhost:8000/redoc

2장 나이브 베이즈 — 스팸 분류 시스템
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from api.routers import classify, monitor

# ── 앱 생성
app = FastAPI(
    title="스팸 메일 분류 API",
    description=(
        "나이브 베이즈(Multinomial Naive Bayes) 기반 "
        "실시간 텍스트 스팸 분류 시스템\n\n"
        "## 주요 기능\n"
        "- **단일 메시지 분류**: POST /api/v1/predict\n"
        "- **배치 분류**: POST /api/v1/predict/batch\n"
        "- **통계 조회**: GET /api/v1/stats\n"
        "- **성능 모니터링**: GET /api/v1/monitor/performance\n"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 정적 파일 & 템플릿
static_dir   = Path("static")
template_dir = Path("api/templates")
static_dir.mkdir(exist_ok=True)

if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

templates = Jinja2Templates(directory=str(template_dir))

# ── 라우터 등록
app.include_router(classify.router, prefix="/api/v1")
app.include_router(monitor.router,  prefix="/api/v1")


# ── 웹 UI 메인 페이지
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ── 앱 시작 이벤트: 모델 사전 로드
@app.on_event("startup")
async def startup():
    print("\n" + "=" * 50)
    print("  스팸 분류 서비스 시작")
    print("=" * 50)
    try:
        from api.services.spam_service import get_pipeline
        get_pipeline()
        print("  모델 로드 완료")
    except FileNotFoundError:
        print("  [경고] 모델 파일 없음 — python model/spam_classifier.py 실행 필요")
    print("  Swagger UI: http://localhost:8000/docs")
    print("=" * 50 + "\n")


# ── 앱 종료 이벤트
@app.on_event("shutdown")
async def shutdown():
    print("\n  서비스 종료")
