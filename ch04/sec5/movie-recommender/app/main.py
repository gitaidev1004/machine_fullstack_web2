# ============================================================
# FastAPI 앱 진입점: app/main.py
# ============================================================
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from app.routers import recommend

app = FastAPI(
    title="영화 추천 시스템",
    description="협업 필터링(SVD + Content-Based Hybrid) 기반 영화 추천 API",
    version="2.0.0",
)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="app/templates")
app.include_router(recommend.router, prefix="/api/v1")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home(request: Request):
    return templates.TemplateResponse("recommend.html", {"request": request})


@app.on_event("startup")
async def startup():
    from app.services.rec_service import load_model
    try:
        load_model()
        print("[시작] 추천 모델 로드 완료.")
    except FileNotFoundError as e:
        print(f"[경고] {e}")
