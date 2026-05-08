from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import predict, student_predict

app = FastAPI(
    title='ML 예측 서비스 API',
    description='scikit-learn 모델 기반 예측 REST API',
    version='1.0.0',
)

# CORS 설정 (웹 UI에서 API 호출 허용)
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

# 라우터 등록
app.include_router(predict.router,         prefix='/api/v1')
app.include_router(student_predict.router, prefix='/api/v1')


@app.on_event('startup')
async def startup():
    print('ML 예측 서비스 시작')


@app.get('/')
async def root():
    return {
        'message': 'ML 예측 서비스 API',
        'docs':    '/docs',
        'health':  '/api/v1/health',
    }
