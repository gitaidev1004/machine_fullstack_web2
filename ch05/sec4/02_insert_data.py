# ============================================================
# 고객 구매 예측 테이블 생성 및 더미 데이터 삽입
# ============================================================
import numpy as np
import psycopg2, psycopg2.extras
from contextlib import contextmanager
import os

DB_CONFIG = {
    "host":     os.getenv("DB_HOST",  "localhost"),
    "port":     int(os.getenv("DB_PORT",  "5432")),
    "database": os.getenv("DB_NAME",  "company"),
    "user":     os.getenv("DB_USER",  "mluser"),
    "password": os.getenv("DB_PASS",  "mlpassword"),
}

@contextmanager
def get_db_connection():
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    finally:
        if conn and not conn.closed:
            conn.close()

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS customers_ecom (
    customer_id      SERIAL        PRIMARY KEY,
    signup_date      DATE          NOT NULL,
    gender           CHAR(1)       CHECK (gender IN ('M','F','O')),
    age_group        VARCHAR(20),
    region           VARCHAR(50),
    membership_tier  VARCHAR(20)   DEFAULT 'Bronze',
    created_at       TIMESTAMP     DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS customer_features (
    feature_id           SERIAL        PRIMARY KEY,
    customer_id          INTEGER       REFERENCES customers_ecom(customer_id),
    snapshot_date        DATE          NOT NULL,
    total_orders         INTEGER       DEFAULT 0,
    total_spent          NUMERIC(12,2) DEFAULT 0,
    avg_order_value      NUMERIC(10,2) DEFAULT 0,
    days_since_last_order INTEGER,
    orders_last_30d      INTEGER       DEFAULT 0,
    orders_last_90d      INTEGER       DEFAULT 0,
    page_views_7d        INTEGER       DEFAULT 0,
    cart_adds_7d         INTEGER       DEFAULT 0,
    email_opens_30d      INTEGER       DEFAULT 0,
    email_clicks_30d     INTEGER       DEFAULT 0,
    recency_score        SMALLINT,
    frequency_score      SMALLINT,
    monetary_score       SMALLINT,
    fav_category         VARCHAR(50),
    will_purchase_30d    BOOLEAN,
    UNIQUE (customer_id, snapshot_date)
);
"""

TIERS       = ["Bronze","Silver","Gold","VIP"]
TIER_PROBS  = [0.50, 0.30, 0.15, 0.05]
REGIONS     = ["서울","경기","인천","부산","대구"]
CATEGORIES  = ["전자제품","의류","식품","생활용품","화장품"]


def generate_customers(n=10000, seed=42):
    rng = np.random.RandomState(seed)
    from datetime import date, timedelta
    today = date(2024, 6, 1)
    cust_recs, feat_recs = [], []

    for i in range(1, n+1):
        tier     = rng.choice(TIERS, p=TIER_PROBS)
        gender   = rng.choice(["M","F","O"], p=[0.48,0.48,0.04])
        age_grp  = rng.choice(["20s","30s","40s","50s"], p=[0.25,0.35,0.25,0.15])
        region   = rng.choice(REGIONS)
        signup   = today - timedelta(days=int(rng.randint(30, 1825)))
        cust_recs.append({"gender":gender,"age_group":age_grp,
                           "region":region,"membership_tier":tier,
                           "signup_date":signup.isoformat()})

        mult = {"Bronze":1.0,"Silver":1.5,"Gold":2.5,"VIP":4.0}[tier]
        total_ord  = max(0, int(rng.normal(12*mult, 5)))
        total_sp   = max(0, round(total_ord * float(rng.lognormal(10.5, 0.5)), 2))
        avg_ord    = total_sp/total_ord if total_ord > 0 else 0
        days_since = max(1, int(rng.exponential(30/mult)))
        ord_30d    = max(0, int(rng.normal(2*mult, 1)))
        ord_90d    = max(ord_30d, int(rng.normal(5*mult, 2)))
        page_views = max(0, int(rng.normal(15*mult, 5)))
        cart_adds  = max(0, int(rng.normal(3*mult, 2)))
        em_opens   = max(0, int(rng.normal(4*mult, 2)))
        em_clicks  = max(0, min(em_opens, int(rng.normal(1.5*mult, 1))))
        rfm_r      = max(1, min(5, int(6 - days_since//15)))
        rfm_f      = max(1, min(5, ord_90d//2+1))
        rfm_m      = max(1, min(5, int(total_sp//100000+1)))

        # 구매 확률 (비즈니스 규칙)
        base = 0.15
        if tier in ["Gold","VIP"]:  base += 0.20
        if days_since <= 7:         base += 0.25
        if cart_adds >= 3:          base += 0.15
        if em_clicks >= 2:          base += 0.10
        base = min(0.95, base + float(rng.normal(0, 0.05)))
        will_buy = bool(rng.random() < base)

        feat_recs.append({
            "customer_id": i,
            "snapshot_date": today.isoformat(),
            "total_orders": total_ord, "total_spent": float(total_sp),
            "avg_order_value": round(avg_ord, 2),
            "days_since_last_order": days_since,
            "orders_last_30d": ord_30d, "orders_last_90d": ord_90d,
            "page_views_7d": page_views, "cart_adds_7d": cart_adds,
            "email_opens_30d": em_opens, "email_clicks_30d": em_clicks,
            "recency_score": rfm_r, "frequency_score": rfm_f,
            "monetary_score": rfm_m,
            "fav_category": rng.choice(CATEGORIES),
            "will_purchase_30d": will_buy,
        })
    return cust_recs, feat_recs


def create_tables():
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(CREATE_SQL)
        conn.commit()
    print("테이블 생성 완료")


def insert_all():
    cust, feat = generate_customers(n=10000)
    n_buy = sum(1 for f in feat if f["will_purchase_30d"])
    print(f"생성: {len(cust):,}명  구매 예정: {n_buy:,}명 ({n_buy/len(feat)*100:.1f}%)")

    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("TRUNCATE TABLE customer_features, customers_ecom RESTART IDENTITY CASCADE")
        psycopg2.extras.execute_batch(cur, """
            INSERT INTO customers_ecom (gender, age_group, region, membership_tier, signup_date)
            VALUES (%(gender)s, %(age_group)s, %(region)s, %(membership_tier)s, %(signup_date)s)
        """, cust, page_size=500)
        psycopg2.extras.execute_batch(cur, """
            INSERT INTO customer_features
              (customer_id, snapshot_date, total_orders, total_spent, avg_order_value,
               days_since_last_order, orders_last_30d, orders_last_90d, page_views_7d,
               cart_adds_7d, email_opens_30d, email_clicks_30d, recency_score,
               frequency_score, monetary_score, fav_category, will_purchase_30d)
            VALUES
              (%(customer_id)s, %(snapshot_date)s, %(total_orders)s, %(total_spent)s,
               %(avg_order_value)s, %(days_since_last_order)s, %(orders_last_30d)s,
               %(orders_last_90d)s, %(page_views_7d)s, %(cart_adds_7d)s,
               %(email_opens_30d)s, %(email_clicks_30d)s, %(recency_score)s,
               %(frequency_score)s, %(monetary_score)s, %(fav_category)s,
               %(will_purchase_30d)s)
        """, feat, page_size=500)
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM customer_features")
        print(f"DB 삽입 완료: {cur.fetchone()[0]:,}건")


if __name__ == "__main__":
    create_tables()
    insert_all()
