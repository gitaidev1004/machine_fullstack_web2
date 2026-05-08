-- =============================================
-- 1장 실습용 DB 스키마
-- =============================================

-- 예측 로그 테이블
CREATE TABLE IF NOT EXISTS prediction_log (
    id           SERIAL PRIMARY KEY,
    input_json   JSONB         NOT NULL,  -- 입력 특성 전체
    prediction   NUMERIC(12,4) NOT NULL,  -- 예측값
    model_ver    VARCHAR(50),             -- 모델 버전
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 인덱스
CREATE INDEX IF NOT EXISTS idx_pred_log_created ON prediction_log(created_at);
CREATE INDEX IF NOT EXISTS idx_pred_log_model   ON prediction_log(model_ver);

-- 원시 데이터 예시 테이블 (배치 예측용)
CREATE TABLE IF NOT EXISTS raw_data (
    id        SERIAL PRIMARY KEY,
    feature1  NUMERIC,
    feature2  NUMERIC,
    feature3  NUMERIC,
    predicted BOOLEAN DEFAULT FALSE
);
