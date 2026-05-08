# ============================================================
# PostgreSQL 연결 설정
# ============================================================
import psycopg2
from contextlib import contextmanager
import os
from psycopg2 import sql

# ─────────────────────────────────────────────────────
# 1. DB 접속 설정 (환경 변수 우선, 기본값 제공)
# ─────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     os.getenv("DB_HOST",  "localhost"),
    "port":     int(os.getenv("DB_PORT",  "5432")),
    "database": os.getenv("DB_NAME",  "company"),
    "user":     os.getenv("DB_USER",  "mluser"),
    "password": os.getenv("DB_PASS",  "mlpassword"),
}

@contextmanager
def get_db_connection():
    """데이터베이스 연결 컨텍스트 매니저"""
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    except psycopg2.OperationalError as e:
        print(f"[오류] DB 연결 실패: {e}")
        raise
    finally:
        if conn and not conn.closed:
            conn.close()

# ─────────────────────────────────────────────────────
# 2. 스키마 생성 SQL 정의
# ─────────────────────────────────────────────────────
SCHEMA_SQL = """
-- 1. 고객 기본 정보 테이블
CREATE TABLE IF NOT EXISTS customers_ecom (
    customer_id     SERIAL          PRIMARY KEY,
    customer_name   VARCHAR(100)    NOT NULL,
    signup_date     DATE            NOT NULL,
    gender          CHAR(1)         CHECK (gender IN ('M','F','O')),
    age_group       VARCHAR(20)     CHECK (age_group IN ('10s','20s','30s','40s','50s','60s+')),
    region          VARCHAR(50),
    membership_tier VARCHAR(20)     DEFAULT 'Bronze' CHECK (membership_tier IN ('Bronze','Silver','Gold','VIP')),
    created_at      TIMESTAMP       DEFAULT CURRENT_TIMESTAMP
);

-- 2. 고객 행동 특성 테이블 (ML 입력 특성)
CREATE TABLE IF NOT EXISTS customer_features (
    feature_id          SERIAL          PRIMARY KEY,
    customer_id         INTEGER         REFERENCES customers_ecom(customer_id),
    snapshot_date       DATE            NOT NULL,
    total_orders        INTEGER         DEFAULT 0,
    total_spent         NUMERIC(12,2)   DEFAULT 0,
    avg_order_value     NUMERIC(10,2)   DEFAULT 0,
    days_since_last_order INTEGER,
    orders_last_30d     INTEGER         DEFAULT 0,
    orders_last_90d     INTEGER         DEFAULT 0,
    page_views_7d       INTEGER         DEFAULT 0,
    cart_adds_7d        INTEGER         DEFAULT 0,
    wishlist_adds_7d    INTEGER         DEFAULT 0,
    search_count_7d     INTEGER         DEFAULT 0,
    email_opens_30d     INTEGER         DEFAULT 0,
    email_clicks_30d    INTEGER         DEFAULT 0,
    fav_category        VARCHAR(50),
    category_diversity  INTEGER         DEFAULT 1,
    recency_score       SMALLINT,
    frequency_score     SMALLINT,
    monetary_score      SMALLINT,
    will_purchase_30d   BOOLEAN,
    recorded_at         TIMESTAMP       DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (customer_id, snapshot_date)
);

-- 3. 예측 결과 테이블
CREATE TABLE IF NOT EXISTS purchase_predictions (
    pred_id         BIGSERIAL       PRIMARY KEY,
    customer_id     INTEGER         REFERENCES customers_ecom(customer_id),
    model_version   VARCHAR(20)     NOT NULL DEFAULT 'v1.0',
    purchase_prob   NUMERIC(6,5)    NOT NULL,
    purchase_pred   BOOLEAN         NOT NULL,
    segment         VARCHAR(20)     NOT NULL CHECK (segment IN ('HOT','WARM','COLD','DORMANT')),
    predicted_at    TIMESTAMP       DEFAULT CURRENT_TIMESTAMP
);

-- 4. 인덱스 생성 (이미 있는 경우 무시하도록 별도 처리 권장되나 SQL 표준에 따라 기본 작성)
CREATE INDEX IF NOT EXISTS idx_cf_customer    ON customer_features(customer_id);
CREATE INDEX IF NOT EXISTS idx_cf_snapshot    ON customer_features(snapshot_date);
CREATE INDEX IF NOT EXISTS idx_cf_target      ON customer_features(will_purchase_30d);
CREATE INDEX IF NOT EXISTS idx_pp_customer    ON purchase_predictions(customer_id);
CREATE INDEX IF NOT EXISTS idx_pp_segment     ON purchase_predictions(segment);

-- 5. 마케팅 세그먼트 뷰 (OR REPLACE로 기존 뷰 업데이트 가능)
CREATE OR REPLACE VIEW marketing_segments AS
SELECT
    c.customer_id, c.customer_name,
    c.membership_tier,
    pp.purchase_prob,
    pp.segment,
    cf.days_since_last_order,
    cf.total_spent,
    pp.predicted_at
FROM purchase_predictions pp
JOIN customers_ecom c USING (customer_id)
JOIN customer_features cf USING (customer_id)
WHERE pp.predicted_at = (
    SELECT MAX(predicted_at) FROM purchase_predictions pp2
    WHERE pp2.customer_id = pp.customer_id
);
"""

# ─────────────────────────────────────────────────────
# 3. 초기화 실행 함수
# ─────────────────────────────────────────────────────
def initialize_database():
    """데이터베이스 연결 테스트 및 스키마 생성"""
    print(f"[{DB_CONFIG['host']}] PostgreSQL 서버 연결 시도 중...")
    
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                # 1. 연결 확인
                cur.execute("SELECT version();")
                version = cur.fetchone()[0]
                print(f"연결 성공: {version[:50]}...")
                
                # 2. 스키마 실행
                print("스키마 및 인덱스 생성 중 (존재하지 않는 경우에만)...")
                cur.execute(SCHEMA_SQL)
                
                # 3. 변경사항 커밋
                conn.commit()
                print("데이터베이스 초기화 완료.")

    except Exception as e:
        print(f"데이터베이스 초기화 중 오류 발생: {e}")

if __name__ == "__main__":
    initialize_database()