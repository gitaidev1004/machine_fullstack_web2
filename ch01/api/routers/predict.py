import os
import numpy as np
import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=['일반 예측'])

# 모델 파일이 없을 경우 None으로 처리 (서버 시작 오류 방지)
_MODEL_PATH = 'model/saved/best_pipeline.joblib'
MODEL = joblib.load(_MODEL_PATH) if os.path.exists(_MODEL_PATH) else None


class InputData(BaseModel):
    feature1: float = Field(..., description='특성 1')
    feature2: float = Field(..., description='특성 2')
    feature3: float = Field(..., description='특성 3')


class OutputData(BaseModel):
    prediction: float
    message:    str


@router.post('/predict', response_model=OutputData,
             summary='단일 예측')
async def predict(data: InputData):
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail='모델 파일이 없습니다. 먼저 model/pipeline.py를 실행해 모델을 학습하세요.'
        )
    try:
        X    = np.array([[data.feature1, data.feature2, data.feature3]])
        pred = float(MODEL.predict(X)[0])
        return {'prediction': pred,
                'message': f'예측값: {pred:.4f}'}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get('/health', summary='서비스 상태 확인')
async def health():
    return {
        'status':       'ok',
        'version':      '1.0.0',
        'model_loaded': MODEL is not None,
    }
