-- ============================================================
-- db/schema.sql
-- 사용자 메시지 분류 로그 테이블 DDL
-- 2장 나이브 베이즈 — 스팸 분류 시스템
--
-- 실행 방법:
--   psql -U mluser -d mldb -f db/schema.sql
--   또는
--   docker exec -i ml-postgres psql -U mluser -d mldb < db/schema.sql
-- ============================================================

-- ──────────────────────────────────────
-- 메시지 분류 로그 테이블
-- ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS message_log (
    id            SERIAL          PRIMARY KEY,
    message_raw   TEXT            NOT NULL,           -- 원본 메시지
    message_clean TEXT,                               -- 전처리된 메시지
    prediction    VARCHAR(10)     NOT NULL             -- 'spam' / 'ham'
                  CHECK (prediction IN ('spam', 'ham')),
    spam_prob     NUMERIC(6, 4)   NOT NULL             -- 스팸 확률 (0~1)
                  CHECK (spam_prob >= 0 AND spam_prob <= 1),
    ham_prob      NUMERIC(6, 4)   NOT NULL             -- 정상 확률 (0~1)
                  CHECK (ham_prob  >= 0 AND ham_prob  <= 1),
    model_ver     VARCHAR(50)     DEFAULT '1.0.0',     -- 사용 모델 버전
    source        VARCHAR(50)     DEFAULT 'api',       -- 요청 출처 (api/web/batch)
    feedback      VARCHAR(10)                          -- 사용자 피드백 ('정답'/'오답')
                  CHECK (feedback IN ('정답', '오답') OR feedback IS NULL),
    created_at    TIMESTAMP       DEFAULT CURRENT_TIMESTAMP
);

-- ──────────────────────────────────────
-- 인덱스 생성
-- ──────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_msg_prediction ON message_log(prediction);
CREATE INDEX IF NOT EXISTS idx_msg_created    ON message_log(created_at);
CREATE INDEX IF NOT EXISTS idx_msg_model_ver  ON message_log(model_ver);
CREATE INDEX IF NOT EXISTS idx_msg_source     ON message_log(source);

-- ──────────────────────────────────────
-- 일별 스팸 통계 뷰
-- ──────────────────────────────────────
CREATE OR REPLACE VIEW v_spam_stats AS
SELECT
    DATE(created_at)                                        AS log_date,
    COUNT(*)                                                AS total_messages,
    SUM(CASE WHEN prediction = 'spam' THEN 1 ELSE 0 END)   AS spam_count,
    SUM(CASE WHEN prediction = 'ham'  THEN 1 ELSE 0 END)   AS ham_count,
    ROUND(
        100.0 * SUM(CASE WHEN prediction = 'spam' THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    )                                                       AS spam_rate_pct,
    ROUND(AVG(spam_prob)::NUMERIC, 4)                       AS avg_spam_prob,
    ROUND(AVG(ham_prob)::NUMERIC, 4)                        AS avg_ham_prob
FROM message_log
GROUP BY DATE(created_at)
ORDER BY log_date DESC;

-- ──────────────────────────────────────
-- 시간대별 스팸 분포 뷰
-- ──────────────────────────────────────
CREATE OR REPLACE VIEW v_hourly_stats AS
SELECT
    EXTRACT(HOUR FROM created_at)::INTEGER                 AS hour,
    COUNT(*)                                               AS total,
    SUM(CASE WHEN prediction = 'spam' THEN 1 ELSE 0 END)  AS spam_count,
    ROUND(
        100.0 * SUM(CASE WHEN prediction = 'spam' THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    )                                                      AS spam_rate_pct
FROM message_log
GROUP BY EXTRACT(HOUR FROM created_at)
ORDER BY hour;

-- ──────────────────────────────────────
-- 삽입 확인
-- ──────────────────────────────────────
SELECT
    'message_log' AS table_name,
    COUNT(*)      AS row_count
FROM message_log;
