-- ════════════════════════════════════════════════════
-- sql/create_tables.sql
-- PCA 분석 시스템 — PostgreSQL 테이블 생성 DDL
-- 실행: psql -U datauser -d analytics -f sql/create_tables.sql
-- ════════════════════════════════════════════════════

-- ────────────────────────────────────────────
-- 1. PCA 모델 메타데이터 테이블
-- ────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pca_models (
    model_id        SERIAL          PRIMARY KEY,
    model_name      VARCHAR(100)    NOT NULL UNIQUE,
    n_features_in   INTEGER         NOT NULL,
    n_components    INTEGER         NOT NULL,
    total_evr       NUMERIC(6, 4)   NOT NULL,          -- 총 설명 분산 비율
    evr_per_comp    JSONB,                             -- 주성분별 EVR 배열
    feature_names   JSONB,                             -- 원본 특성명 배열
    scaler_mean     JSONB,                             -- StandardScaler 평균
    scaler_std      JSONB,                             -- StandardScaler 표준편차
    description     TEXT,
    created_at      TIMESTAMP       DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON TABLE  pca_models             IS 'PCA 모델 메타데이터 저장';
COMMENT ON COLUMN pca_models.total_evr   IS '선택된 주성분의 누적 설명 분산 비율 (0~1)';
COMMENT ON COLUMN pca_models.evr_per_comp IS '각 주성분의 EVR JSON 배열';


-- ────────────────────────────────────────────
-- 2. 고객 원본 특성 테이블
-- ────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS customers (
    customer_id         SERIAL          PRIMARY KEY,
    -- 구매 행동
    total_amount        NUMERIC(14, 2),
    purchase_count      INTEGER,
    avg_amount          NUMERIC(12, 2),
    recency_days        NUMERIC(8, 2),
    max_single          NUMERIC(12, 2),
    -- 행동 패턴
    visit_count         INTEGER,
    avg_duration        NUMERIC(8, 2),
    click_count         INTEGER,
    cart_add            INTEGER,
    review_count        INTEGER,
    -- 인구통계
    age                 NUMERIC(5, 1),
    tenure_months       NUMERIC(7, 2),
    -- 레이블
    segment             VARCHAR(20),
    created_at          TIMESTAMP       DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_customers_segment  ON customers(segment);
CREATE INDEX IF NOT EXISTS idx_customers_amount   ON customers(total_amount DESC);

COMMENT ON TABLE  customers          IS '고객 원본 특성 데이터';
COMMENT ON COLUMN customers.segment  IS '실제 세그먼트 (Premium/Regular/Inactive)';


-- ────────────────────────────────────────────
-- 3. PCA 변환 결과 테이블
-- ────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pca_results (
    result_id       SERIAL          PRIMARY KEY,
    customer_id     INTEGER         NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    model_id        INTEGER         NOT NULL REFERENCES pca_models(model_id),
    pc_values       JSONB           NOT NULL,   -- 주성분 값 배열 [pc1, pc2, ...]
    cluster_label   SMALLINT,                   -- K-Means 클러스터 번호 (0-based)
    anomaly_score   NUMERIC(12, 8),             -- 재구성 오류 (MSE)
    is_anomaly      BOOLEAN         DEFAULT FALSE,
    created_at      TIMESTAMP       DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_pca_results_customer ON pca_results(customer_id);
CREATE INDEX IF NOT EXISTS idx_pca_results_cluster  ON pca_results(cluster_label);
CREATE INDEX IF NOT EXISTS idx_pca_results_anomaly  ON pca_results(is_anomaly) WHERE is_anomaly = TRUE;
CREATE INDEX IF NOT EXISTS idx_pca_results_score    ON pca_results(anomaly_score DESC);

COMMENT ON TABLE  pca_results               IS 'PCA 차원 축소 결과 및 군집/이상치 정보';
COMMENT ON COLUMN pca_results.pc_values     IS 'JSON 배열 형태의 주성분 값';
COMMENT ON COLUMN pca_results.anomaly_score IS '재구성 오류 기반 이상치 점수 (높을수록 이상치 가능성)';


-- ────────────────────────────────────────────
-- 4. 유용한 뷰(View) 생성
-- ────────────────────────────────────────────

-- 클러스터별 고객 요약 뷰
CREATE OR REPLACE VIEW v_cluster_summary AS
SELECT
    r.cluster_label,
    COUNT(*)                                              AS total_customers,
    SUM(CASE WHEN r.is_anomaly THEN 1 ELSE 0 END)         AS anomaly_count,
    ROUND(AVG(c.total_amount)::NUMERIC, 0)                AS avg_total_amount,
    ROUND(AVG(c.purchase_count)::NUMERIC, 1)              AS avg_purchase_count,
    ROUND(AVG(c.recency_days)::NUMERIC, 1)                AS avg_recency_days,
    ROUND(AVG(c.visit_count)::NUMERIC, 1)                 AS avg_visit_count,
    ROUND(100.0 * SUM(CASE WHEN r.is_anomaly THEN 1 ELSE 0 END)
          / NULLIF(COUNT(*), 0), 2)                       AS anomaly_rate_pct
FROM pca_results r
JOIN customers c USING (customer_id)
GROUP BY r.cluster_label;

COMMENT ON VIEW v_cluster_summary IS '클러스터별 고객 요약 통계';


-- 이상치 고객 상세 뷰
CREATE OR REPLACE VIEW v_anomaly_customers AS
SELECT
    c.customer_id,
    c.segment,
    ROUND(r.anomaly_score::NUMERIC, 6)  AS anomaly_score,
    ROUND(c.total_amount::NUMERIC, 0)   AS total_amount,
    c.purchase_count,
    ROUND(c.recency_days::NUMERIC, 1)   AS recency_days,
    r.cluster_label,
    r.created_at
FROM pca_results r
JOIN customers c USING (customer_id)
WHERE r.is_anomaly = TRUE
ORDER BY r.anomaly_score DESC;

COMMENT ON VIEW v_anomaly_customers IS '이상치로 분류된 고객 상세 목록';


-- ────────────────────────────────────────────
-- 5. 확인 쿼리
-- ────────────────────────────────────────────
SELECT
    schemaname,
    tablename,
    pg_size_pretty(pg_total_relation_size(schemaname || '.' || tablename)) AS size
FROM pg_tables
WHERE schemaname = 'public'
ORDER BY pg_total_relation_size(schemaname || '.' || tablename) DESC;
