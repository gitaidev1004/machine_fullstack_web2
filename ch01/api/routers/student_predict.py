import os
import numpy as np
import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix='/student', tags=['학생 합격 예측'])

_PIPE_PATH = 'model/saved/student_pipe.joblib'
PIPE = joblib.load(_PIPE_PATH) if os.path.exists(_PIPE_PATH) else None


class StudentInput(BaseModel):
    score:          float = Field(..., ge=0,  le=100, description='점수 (0~100)')
    attendance:     float = Field(..., ge=0,  le=100, description='출석률 % (0~100)')
    extra_activity: int   = Field(..., ge=0,  le=10,  description='과외활동 수 (0~10)')


class StudentOutput(BaseModel):
    passed:      int
    probability: float
    message:     str


@router.post('/predict', response_model=StudentOutput,
             summary='학생 합격 여부 예측')
async def predict_student(data: StudentInput):
    if PIPE is None:
        raise HTTPException(
            status_code=503,
            detail='모델 파일이 없습니다. 먼저 model/train_student.py를 실행해 모델을 학습하세요.'
        )
    try:
        X     = np.array([[data.score, data.attendance, data.extra_activity]])
        pred  = int(PIPE.predict(X)[0])
        prob  = float(PIPE.predict_proba(X)[0][1])
        label = '합격' if pred == 1 else '불합격'
        return {
            'passed':      pred,
            'probability': round(prob, 4),
            'message':     f'{label} (확률: {prob * 100:.1f}%)',
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
