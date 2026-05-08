"""
service/batch_classify.py
배치 분류 및 DB 일괄 저장 서비스

2장 나이브 베이즈 — 스팸 분류 시스템
실행: python service/batch_classify.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import psycopg2.extras
from db.connection import get_conn
from model.text_preprocessor import preprocess_text

# 모델 로드
PIPE_PATH = Path("model/saved/spam_pipeline.joblib")


def _load_pipeline():
    if not PIPE_PATH.exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {PIPE_PATH}\n"
            "먼저 python model/spam_classifier.py 를 실행하세요."
        )
    return joblib.load(PIPE_PATH)


def batch_classify_and_save(
    messages: list,
    source:    str = "batch",
    model_ver: str = "1.0.0",
) -> dict:
    """
    메시지 목록을 일괄 분류하여 DB에 저장합니다.

    Args:
        messages:  분류할 메시지 리스트
        source:    요청 출처
        model_ver: 모델 버전

    Returns:
        {
            "total":      처리 건수,
            "spam_count": 스팸 건수,
            "ham_count":  정상 건수,
            "results":    [{"text", "prediction", "spam_prob"}, ...]
        }
    """
    pipe    = _load_pipeline()
    cleaned = [preprocess_text(m) for m in messages]
    preds   = pipe.predict(cleaned)
    probas  = pipe.predict_proba(cleaned)

    # DB 일괄 삽입
    records = [
        (
            msg, clean,
            "spam" if pred == 1 else "ham",
            float(proba[1]),
            float(proba[0]),
            model_ver,
            source,
        )
        for msg, clean, pred, proba
        in zip(messages, cleaned, preds, probas)
    ]

    sql = """
        INSERT INTO message_log
            (message_raw, message_clean, prediction,
             spam_prob, ham_prob, model_ver, source)
        VALUES %s
    """
    try:
        with get_conn() as conn:
            cur = conn.cursor()
            psycopg2.extras.execute_values(cur, sql, records, page_size=500)
            conn.commit()
        db_saved = True
    except Exception as e:
        print(f"[경고] DB 저장 실패: {e}")
        db_saved = False

    spam_count = int(sum(preds))
    results = [
        {
            "text":       msg[:80],
            "prediction": "spam" if p == 1 else "ham",
            "spam_prob":  round(float(pr[1]), 4),
        }
        for msg, p, pr in zip(messages, preds, probas)
    ]

    summary = {
        "total":      len(messages),
        "spam_count": spam_count,
        "ham_count":  len(messages) - spam_count,
        "db_saved":   db_saved,
        "results":    results,
    }

    print(f"[배치 완료] 총 {summary['total']}건 "
          f"| 스팸 {summary['spam_count']}건 "
          f"| 정상 {summary['ham_count']}건")
    return summary


if __name__ == "__main__":
    test_messages = [
        "Win a FREE iPhone NOW! Call 010-0000-0000",
        "Dinner tonight at 7pm?",
        "URGENT: Your account has been suspended. Verify immediately!",
        "Happy birthday! See you at the party.",
        "FREE ENTRY: Win a 1000 pound prize. Text WIN to 87121",
        "Please call me when you get a chance.",
        "Congratulations! You've been selected for a special reward.",
        "Meeting rescheduled to 3pm tomorrow.",
    ]

    print("=" * 55)
    print("  배치 스팸 분류 테스트")
    print("=" * 55)

    summary = batch_classify_and_save(test_messages, source="test")

    print(f"\n{'메시지':50s}  {'분류':6s}  {'스팸확률':8s}")
    print("-" * 70)
    for r in summary["results"]:
        label = "🚨 스팸" if r["prediction"] == "spam" else "✅ 정상"
        print(f"{r['text'][:50]:50s}  {label}  {r['spam_prob']:.4f}")
