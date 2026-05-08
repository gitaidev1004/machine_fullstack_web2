# ============================================================
# FastAPI 앱 진입점: app/main.py
# ============================================================
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from app.routers import predict

app = FastAPI(
    title="고객 구매 예측 시스템",
    description="LightGBM 기반 고객 구매 가능성 예측 대시보드",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="app/templates")
app.include_router(predict.router, prefix="/api/v1")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.on_event("startup")
async def startup():
    from app.services.ml_service import load_model
    try:
        load_model()
        print("[시작] 구매 예측 모델 로드 완료.")
    except FileNotFoundError as e:
        print(f"[경고] {e}")
