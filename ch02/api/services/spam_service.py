"""
api/services/spam_service.py
스팸 분류 예측 서비스 레이어

2장 나이브 베이즈 — 스팸 분류 시스템
"""

import sys
import joblib
from pathlib import Path
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from model.text_preprocessor import preprocess_text
from db.message_store import save_classification

MODEL_PATH = Path("model/saved/spam_pipeline.joblib")
MODEL_VER  = "1.0.0"


@lru_cache(maxsize=1)
def get_pipeline():
    """
    파이프라인을 싱글턴 패턴으로 로드합니다.
    앱 시작 시 1회만 로드되어 이후 요청에서 재사용됩니다.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}\n"
            "먼저 python model/spam_classifier.py 를 실행하세요."
        )
    pipe = joblib.load(MODEL_PATH)
    print(f"[서비스] 스팸 분류 파이프라인 로드 완료: {MODEL_PATH}")
    return pipe


def _get_confidence(spam_prob: float, ham_prob: float) -> str:
    """예측 확률에 따른 신뢰도 등급 반환"""
    max_prob = max(spam_prob, ham_prob)
    if max_prob >= 0.90:
        return "high"
    elif max_prob >= 0.70:
        return "medium"
    else:
        return "low"


def classify_message(text: str, source: str = "api") -> dict:
    """
    단일 메시지를 분류하고 결과를 DB에 저장합니다.

    Args:
        text:   분류할 원본 텍스트
        source: 요청 출처

    Returns:
        분류 결과 딕셔너리
    """
    pipe = get_pipeline()

    # 1. 전처리
    text_clean = preprocess_text(text)

    # 2. 예측
    pred      = int(pipe.predict([text_clean])[0])
    proba     = pipe.predict_proba([text_clean])[0]
    spam_prob = float(proba[1])
    ham_prob  = float(proba[0])

    # 3. 신뢰도 결정
    confidence        = _get_confidence(spam_prob, ham_prob)
    prediction_label  = "spam" if pred == 1 else "ham"
    label_kr          = "스팸" if pred == 1 else "정상"

    # 4. DB 저장
    try:
        log_id = save_classification(
            msg_raw=text,
            msg_clean=text_clean,
            prediction=prediction_label,
            spam_prob=spam_prob,
            ham_prob=ham_prob,
            source=source,
            model_ver=MODEL_VER,
        )
    except Exception as e:
        print(f"[경고] DB 저장 실패: {e}")
        log_id = -1

    return {
        "log_id":     log_id,
        "prediction": prediction_label,
        "is_spam":    pred == 1,
        "spam_prob":  round(spam_prob, 4),
        "ham_prob":   round(ham_prob, 4),
        "confidence": confidence,
        "message":    f"[{label_kr}] 스팸 확률: {spam_prob * 100:.1f}%",
        "text_clean": text_clean,
    }


def classify_batch(texts: list, source: str = "batch") -> list:
    """
    여러 메시지를 일괄 분류합니다.

    Args:
        texts:  분류할 텍스트 목록
        source: 요청 출처

    Returns:
        분류 결과 목록
    """
    return [classify_message(t, source) for t in texts]
