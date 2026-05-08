# ============================================================
# FastAPI 앱 진입점: app/main.py
# ============================================================
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from app.routers import recommend

app = FastAPI(
    title="연관 규칙 기반 상품 추천 시스템",
    description="FP-Growth Association Rules 기반 '함께 구매된 상품' 추천 API",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="app/templates")
app.include_router(recommend.router, prefix="/api/v1")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.on_event("startup")
async def startup():
    from app.services.rule_service import load_rules
    try:
        load_rules()
        print("[시작] 연관 규칙 모델 로드 완료.")
    except FileNotFoundError as e:
        print(f"[경고] {e}")
