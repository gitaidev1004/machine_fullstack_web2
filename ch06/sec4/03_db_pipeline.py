# ============================================================
# DB → FP-Growth + 규칙 DB 저장
# ============================================================
import pandas as pd
import numpy as np
import psycopg2, psycopg2.extras, joblib, os, json
from contextlib import contextmanager
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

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

PRODUCTS = {
    'P001':'화이트 하트 캔들홀더','P002':'빈티지 앨범 3종 세트',
    'P003':'체크무늬 런치백','P004':'프리미엄 머그컵',
    'P005':'주방 타이머','P006':'패브릭 파우치 소',
    'P007':'패브릭 파우치 대','P008':'스트라이프 텀블러',
    'P009':'우드 프레임 시계','P010':'세라믹 꽃병 소',
    'P011':'세라믹 꽃병 대','P012':'향기 캔들 라벤더',
    'P013':'향기 캔들 로즈','P014':'리넨 쿠션 커버',
    'P015':'메탈 포크&나이프','P016':'크리스마스 오너먼트',
    'P017':'레더 카드지갑','P018':'실크 스카프',
    'P019':'핸드메이드 비누 세트','P020':'에코백 대형',
}

MIN_SUPPORT    = 0.03
MIN_CONFIDENCE = 0.40
MIN_LIFT       = 1.20


def load_transactions_from_db():
    query = """
        SELECT i.invoice_no, ARRAY_AGG(DISTINCT ii.product_id) AS product_ids
        FROM shop_invoices i
        JOIN shop_invoice_items ii USING (invoice_no)
        WHERE NOT i.is_cancelled
        GROUP BY i.invoice_no
        HAVING COUNT(DISTINCT ii.product_id) >= 2
        ORDER BY i.invoice_no
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(query, conn)
    transactions = df['product_ids'].tolist()
    print(f"로드: {len(transactions):,}건 거래")
    return transactions


def run_fpgrowth_pipeline():
    transactions = load_transactions_from_db()

    te     = TransactionEncoder()
    df_enc = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)
    print(f"바스켓 행렬: {df_enc.shape}  밀도: {(df_enc>0).sum().sum()/df_enc.size*100:.2f}%")

    freq_sets = fpgrowth(df_enc, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)
    rules_df  = association_rules(freq_sets, metric='lift', min_threshold=MIN_LIFT,
                                   num_itemsets=len(freq_sets))
    rules_df  = rules_df[rules_df['confidence'] >= MIN_CONFIDENCE]
    rules_df  = rules_df.sort_values('lift', ascending=False)
    print(f"생성 규칙: {len(rules_df)}개 (min_support={MIN_SUPPORT}, min_conf={MIN_CONFIDENCE}, min_lift={MIN_LIFT})")

    # 규칙 DB 저장
    sql = """
        INSERT INTO association_rules_store
            (antecedents, consequents, support, confidence, lift,
             model_version, min_support, min_confidence)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING
    """
    records = [
        (json.dumps(sorted(list(row['antecedents']))),
         json.dumps(sorted(list(row['consequents']))),
         float(round(row['support'],    6)),
         float(round(row['confidence'], 6)),
         float(round(row['lift'],       6)),
         'v1.0', MIN_SUPPORT, MIN_CONFIDENCE)
        for _, row in rules_df.iterrows()
    ]
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE association_rules_store SET is_active=FALSE WHERE model_version!='v1.0'")
        cur.executemany(sql, records)
        conn.commit()
    print(f"DB 저장 완료: {len(records)}개 규칙")

    # 모델 아티팩트 저장
    os.makedirs("models", exist_ok=True)
    artifact = {
        'freq_itemsets':  freq_sets,
        'rules':          rules_df,
        'products':       PRODUCTS,
        'model_version':  'v1.0',
        'min_support':    MIN_SUPPORT,
        'min_confidence': MIN_CONFIDENCE,
        'min_lift':       MIN_LIFT,
        'n_transactions': len(transactions),
    }
    joblib.dump(artifact, "models/assoc_rules_v1.joblib", compress=3)
    print("모델 저장: models/assoc_rules_v1.joblib")
    return artifact


if __name__ == "__main__":
    run_fpgrowth_pipeline()
