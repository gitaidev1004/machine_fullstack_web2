"""
db/message_store.py
메시지 분류 결과 CRUD 및 통계 쿼리 모듈

2장 나이브 베이즈 — 스팸 분류 시스템
"""

import psycopg2.extras
from db.connection import get_conn


# ──────────────────────────────────────
# CREATE
# ──────────────────────────────────────

def save_classification(
    msg_raw:   str,
    msg_clean: str,
    prediction: str,
    spam_prob:  float,
    ham_prob:   float,
    source:     str = "api",
    model_ver:  str = "1.0.0",
) -> int:
    """
    분류 결과를 DB에 저장하고 생성된 ID를 반환합니다.

    Args:
        msg_raw:    원본 메시지 텍스트
        msg_clean:  전처리된 메시지 텍스트
        prediction: 분류 결과 ('spam' 또는 'ham')
        spam_prob:  스팸 확률 (0.0 ~ 1.0)
        ham_prob:   정상 확률 (0.0 ~ 1.0)
        source:     요청 출처 ('api', 'web', 'batch')
        model_ver:  사용된 모델 버전

    Returns:
        생성된 로그 레코드 ID
    """
    sql = """
        INSERT INTO message_log
            (message_raw, message_clean, prediction,
             spam_prob, ham_prob, model_ver, source)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id
    """
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(sql, (
            msg_raw, msg_clean, prediction,
            round(spam_prob, 4), round(ham_prob, 4),
            model_ver, source,
        ))
        log_id = cur.fetchone()[0]
        conn.commit()
    return log_id


def save_feedback(log_id: int, feedback: str) -> bool:
    """
    사용자 피드백(정답/오답)을 DB에 업데이트합니다.

    Args:
        log_id:   업데이트할 로그 ID
        feedback: '정답' 또는 '오답'

    Returns:
        업데이트 성공 여부
    """
    if feedback not in ("정답", "오답"):
        raise ValueError("feedback은 '정답' 또는 '오답'이어야 합니다.")

    sql = "UPDATE message_log SET feedback = %s WHERE id = %s"
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(sql, (feedback, log_id))
        updated = cur.rowcount
        conn.commit()
    return updated > 0


# ──────────────────────────────────────
# READ
# ──────────────────────────────────────

def get_recent_logs(limit: int = 20) -> list:
    """최근 분류 로그 조회"""
    sql = """
        SELECT
            id,
            prediction,
            spam_prob,
            ham_prob,
            source,
            feedback,
            LEFT(message_raw, 80)  AS msg_preview,
            created_at
        FROM message_log
        ORDER BY created_at DESC
        LIMIT %s
    """
    with get_conn() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(sql, (limit,))
        return [dict(r) for r in cur.fetchall()]


def get_spam_statistics() -> dict:
    """스팸 통계 분석 (전체 / 일별 / 시간대별)"""
    with get_conn() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # 전체 통계
        cur.execute("""
            SELECT
                COUNT(*)                                                AS total_messages,
                SUM(CASE WHEN prediction = 'spam' THEN 1 ELSE 0 END)   AS spam_count,
                SUM(CASE WHEN prediction = 'ham'  THEN 1 ELSE 0 END)   AS ham_count,
                ROUND(
                    100.0 * SUM(CASE WHEN prediction='spam' THEN 1 ELSE 0 END)
                    / NULLIF(COUNT(*), 0), 2
                )                                                       AS spam_rate_pct,
                ROUND(AVG(spam_prob)::NUMERIC, 4)                       AS avg_spam_prob,
                MIN(created_at)                                         AS first_log,
                MAX(created_at)                                         AS last_log
            FROM message_log
        """)
        overall = dict(cur.fetchone())

        # 일별 스팸 통계 (최근 14일)
        cur.execute("SELECT * FROM v_spam_stats LIMIT 14")
        daily = [dict(r) for r in cur.fetchall()]

        # 시간대별 스팸 분포
        cur.execute("SELECT * FROM v_hourly_stats")
        hourly = [dict(r) for r in cur.fetchall()]

        # 모델 버전별 통계
        cur.execute("""
            SELECT
                model_ver,
                COUNT(*)                                               AS total,
                SUM(CASE WHEN prediction='spam' THEN 1 ELSE 0 END)    AS spam_cnt,
                ROUND(AVG(spam_prob)::NUMERIC, 4)                      AS avg_prob
            FROM message_log
            GROUP BY model_ver
            ORDER BY model_ver DESC
        """)
        by_model = [dict(r) for r in cur.fetchall()]

    return {
        "overall":  overall,
        "daily":    daily,
        "hourly":   hourly,
        "by_model": by_model,
    }


def get_performance_estimate() -> dict:
    """피드백 기반 현재 모델 정확도 추정 (최근 7일)"""
    sql = """
        SELECT
            COUNT(*)                                                  AS total_feedback,
            SUM(CASE WHEN feedback = '정답' THEN 1 ELSE 0 END)       AS correct,
            ROUND(
                100.0 * SUM(CASE WHEN feedback = '정답' THEN 1 ELSE 0 END)
                / NULLIF(COUNT(*), 0), 2
            )                                                         AS accuracy_pct
        FROM message_log
        WHERE feedback IS NOT NULL
          AND created_at >= NOW() - INTERVAL '7 days'
    """
    with get_conn() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(sql)
        result = dict(cur.fetchone())

    needs_retrain = (
        result["accuracy_pct"] is not None
        and float(result["accuracy_pct"]) < 90.0
    )
    return {
        "period":             "최근 7일",
        "feedback_count":     result["total_feedback"],
        "correct_count":      result["correct"],
        "estimated_accuracy": result["accuracy_pct"],
        "needs_retrain":      needs_retrain,
        "recommendation":     "재학습 필요" if needs_retrain else "정상 운영 중",
    }


# ──────────────────────────────────────
# 실행 테스트
# ──────────────────────────────────────
if __name__ == "__main__":
    print("=== DB 통계 조회 테스트 ===")
    try:
        logs = get_recent_logs(5)
        print(f"최근 로그: {len(logs)}건")
        for log in logs:
            print(f"  [{log['prediction']:4s}] {log['msg_preview'][:50]}")

        stats = get_spam_statistics()
        overall = stats["overall"]
        print(f"\n전체: {overall['total_messages']}건, "
              f"스팸: {overall['spam_count']}건 "
              f"({overall['spam_rate_pct']}%)")
    except Exception as e:
        print(f"오류: {e}\n  DB가 실행 중인지 확인하세요.")
