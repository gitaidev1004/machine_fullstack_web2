# ============================================================
# 쇼핑몰 테이블 생성 및 더미 데이터 삽입
# ============================================================
import numpy as np
import psycopg2, psycopg2.extras
from contextlib import contextmanager
from datetime import date, timedelta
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
CREATE TABLE IF NOT EXISTS shop_products (
    product_id    VARCHAR(20)   PRIMARY KEY,
    product_name  VARCHAR(200)  NOT NULL,
    category      VARCHAR(50),
    unit_price    NUMERIC(8,0)  NOT NULL,
    is_active     BOOLEAN       DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS shop_invoices (
    invoice_no    VARCHAR(20)   PRIMARY KEY,
    customer_id   INTEGER,
    country       VARCHAR(50)   DEFAULT 'Korea',
    invoice_date  TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    total_amount  NUMERIC(12,2) DEFAULT 0,
    is_cancelled  BOOLEAN       DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS shop_invoice_items (
    item_id       BIGSERIAL     PRIMARY KEY,
    invoice_no    VARCHAR(20)   REFERENCES shop_invoices(invoice_no),
    product_id    VARCHAR(20)   REFERENCES shop_products(product_id),
    quantity      INTEGER       NOT NULL DEFAULT 1 CHECK (quantity > 0),
    unit_price    NUMERIC(8,0)  NOT NULL,
    line_total    NUMERIC(12,2) GENERATED ALWAYS AS (quantity * unit_price) STORED
);

CREATE TABLE IF NOT EXISTS association_rules_store (
    rule_id       SERIAL        PRIMARY KEY,
    antecedents   TEXT          NOT NULL,
    consequents   TEXT          NOT NULL,
    support       NUMERIC(8,6)  NOT NULL,
    confidence    NUMERIC(8,6)  NOT NULL,
    lift          NUMERIC(10,6) NOT NULL,
    model_version VARCHAR(20)   DEFAULT 'v1.0',
    min_support   NUMERIC(6,4),
    min_confidence NUMERIC(6,4),
    generated_at  TIMESTAMP     DEFAULT CURRENT_TIMESTAMP,
    is_active     BOOLEAN       DEFAULT TRUE
);

CREATE INDEX IF NOT EXISTS idx_items_invoice  ON shop_invoice_items(invoice_no);
CREATE INDEX IF NOT EXISTS idx_items_product  ON shop_invoice_items(product_id);
CREATE INDEX IF NOT EXISTS idx_rules_lift     ON association_rules_store(lift DESC);
CREATE INDEX IF NOT EXISTS idx_rules_active   ON association_rules_store(is_active);
"""

SHOP_PRODUCTS = [
    ('P001','화이트 하트 캔들홀더','홈데코',15900),
    ('P002','빈티지 앨범 3종 세트','문구',28000),
    ('P003','체크무늬 런치백','주방',18500),
    ('P004','프리미엄 머그컵','주방',22000),
    ('P005','주방 타이머','주방',12000),
    ('P006','패브릭 파우치 소','잡화',9900),
    ('P007','패브릭 파우치 대','잡화',13900),
    ('P008','스트라이프 텀블러','주방',19800),
    ('P009','우드 프레임 시계','홈데코',45000),
    ('P010','세라믹 꽃병 소','홈데코',31000),
    ('P011','세라믹 꽃병 대','홈데코',48000),
    ('P012','향기 캔들 라벤더','홈데코',17800),
    ('P013','향기 캔들 로즈','홈데코',17800),
    ('P014','리넨 쿠션 커버','홈데코',25000),
    ('P015','메탈 포크&나이프','주방',35000),
    ('P016','크리스마스 오너먼트','홈데코',29000),
    ('P017','레더 카드지갑','잡화',38000),
    ('P018','실크 스카프','패션',55000),
    ('P019','핸드메이드 비누 세트','뷰티',23000),
    ('P020','에코백 대형','잡화',19000),
]
PIDS     = [p[0] for p in SHOP_PRODUCTS]
PRICES   = {p[0]: p[3] for p in SHOP_PRODUCTS}
AFFINITY = [
    ['P001','P012','P013'],['P006','P007','P020'],
    ['P004','P005','P008'],['P010','P011','P009'],
    ['P002','P014','P016'],['P017','P018','P019'],
]


def create_tables():
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute(CREATE_SQL)
        conn.commit()
    print("테이블 생성 완료")


def insert_products():
    sql = """INSERT INTO shop_products (product_id,product_name,category,unit_price)
             VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING"""
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.executemany(sql, SHOP_PRODUCTS)
        conn.commit()
    print(f"상품 {len(SHOP_PRODUCTS)}개 삽입")


def generate_transactions(n=25000, seed=42):
    rng = np.random.RandomState(seed)
    invoices, items = [], []
    base = date(2024, 1, 1)

    for i in range(1, n+1):
        inv_no = f'INV{i:07d}'
        cid    = int(rng.randint(10000, 99999))
        ctry   = rng.choice(['Korea','Japan','US','UK'], p=[0.75,0.10,0.09,0.06])
        inv_dt = base + timedelta(days=int(rng.randint(0, 365)))

        basket = set()
        if rng.random() < 0.70:
            g = AFFINITY[rng.randint(0, len(AFFINITY))]
            basket.update(rng.choice(g, rng.randint(2, len(g)+1), replace=False))
        basket.update(rng.choice(PIDS, rng.randint(0, 3), replace=False))
        if not basket: basket.add(rng.choice(PIDS))

        total = sum(PRICES[p] for p in basket)
        invoices.append({'invoice_no':inv_no,'customer_id':cid,'country':ctry,
                          'invoice_date':inv_dt.isoformat(),'total_amount':float(total)})
        for pid in basket:
            items.append({'invoice_no':inv_no,'product_id':pid,
                           'quantity':int(rng.randint(1,4)),'unit_price':PRICES[pid]})
    return invoices, items


def insert_transactions():
    invoices, items = generate_transactions(n=25000)
    n_buy = sum(1 for r in items if True)
    print(f"생성: {len(invoices):,}건 거래, {len(items):,}건 라인")
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("TRUNCATE TABLE association_rules_store, shop_invoice_items, shop_invoices RESTART IDENTITY CASCADE")
        psycopg2.extras.execute_batch(cur, """
            INSERT INTO shop_invoices (invoice_no,customer_id,country,invoice_date,total_amount)
            VALUES (%(invoice_no)s,%(customer_id)s,%(country)s,%(invoice_date)s,%(total_amount)s)
        """, invoices, page_size=500)
        psycopg2.extras.execute_batch(cur, """
            INSERT INTO shop_invoice_items (invoice_no,product_id,quantity,unit_price)
            VALUES (%(invoice_no)s,%(product_id)s,%(quantity)s,%(unit_price)s)
        """, items, page_size=1000)
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM shop_invoices")
        print(f"거래 {cur.fetchone()[0]:,}건 삽입 완료")


if __name__ == "__main__":
    create_tables()
    insert_products()
    insert_transactions()
