"""
app/main.py
FastAPI 앱 진입점 — PCA 고객 분석 서비스
실행: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

from app.routers import analysis, dashboard

app = FastAPI(
    title="PCA 고객 분석 서비스",
    description="주성분 분석(PCA) 기반 고객 세그먼테이션 및 이상치 탐지 API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS 설정 (개발 환경)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 정적 파일 & 템플릿 설정
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="app/templates")

# 라우터 등록
app.include_router(analysis.router,  prefix="/api/v1")
app.include_router(dashboard.router, prefix="/api/v1")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """대시보드 메인 페이지"""
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.on_event("startup")
async def startup_event():
    """앱 시작 시 PCA 모델 미리 로드 (첫 요청 지연 방지)"""
    try:
        from app.services.pca_service import load_models
        load_models()
        print("✅ PCA 모델 로드 완료. 서비스 준비됨.")
    except FileNotFoundError:
        print("⚠️  저장된 모델 없음. ch03/03_customer_pca.py 를 먼저 실행하세요.")


@app.get("/health")
async def health_check():
    """서비스 상태 확인"""
    return {"status": "ok", "service": "PCA 고객 분석 서비스", "version": "1.0.0"}
