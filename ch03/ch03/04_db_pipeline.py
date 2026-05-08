"""
ch03/04_db_pipeline.py
PostgreSQL 연동 — PCA 결과 저장 및 분석 파이프라인
: DB 연결 → 모델 메타데이터 저장 → 고객/PCA 결과 배치 삽입 → 분석 쿼리
"""

import json
import os
import numpy as np
import pandas as pd
import psycopg2
import psycopg2.extras
import joblib
from contextlib import contextmanager
from dotenv import load_dotenv
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

load_dotenv()   # .env 파일 로드

# ════════════════════════════════════════════════════
# DB 연결 설정
# ════════════════════════════════════════════════════
DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", 5432)),
    "database": os.getenv("DB_NAME", "analytics"),
    "user":     os.getenv("DB_USER", "datauser"),
    "password": os.getenv("DB_PASS", "datapass"),
}


@contextmanager
def get_conn():
    """DB 연결 컨텍스트 매니저 — 자동 커밋/롤백/해제"""
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    except psycopg2.Error as e:
        if conn:
            conn.rollback()
        print(f"DB 오류: {e}")
        raise
    finally:
        if conn and not conn.closed:
            conn.close()


def test_connection():
    """연결 테스트"""
    try:
        with get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT version();")
            version = cur.fetchone()[0]
            print(f"PostgreSQL 연결 성공!\n  버전: {version}")
        return True
    except Exception as e:
        print(f"연결 실패: {e}")
        return False


# ════════════════════════════════════════════════════
# 1. PCA 모델 메타데이터 저장
# ════════════════════════════════════════════════════
def save_pca_model(pca, scaler, feature_names, model_name, description=""):
    """PCA 모델 메타데이터를 pca_models 테이블에 저장"""
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO pca_models
                (model_name, n_features_in, n_components,
                 total_evr, evr_per_comp, feature_names,
                 scaler_mean, scaler_std, description)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (model_name) DO UPDATE
                SET total_evr  = EXCLUDED.total_evr,
                    created_at = CURRENT_TIMESTAMP
            RETURNING model_id
        """, (
            model_name,
            int(pca.n_features_in_),
            int(pca.n_components_),
            float(pca.explained_variance_ratio_.sum()),
            json.dumps(pca.explained_variance_ratio_.tolist()),
            json.dumps(list(feature_names)),
            json.dumps(scaler.mean_.tolist()),
            json.dumps(scaler.scale_.tolist()),
            description,
        ))
        model_id = cur.fetchone()[0]
        conn.commit()
    print(f"PCA 모델 저장 완료 (model_id={model_id}, name='{model_name}')")
    return model_id


# ════════════════════════════════════════════════════
# 2. 고객 원본 데이터 배치 삽입
# ════════════════════════════════════════════════════
def save_customers_batch(df: pd.DataFrame, batch_size: int = 500) -> list:
    """고객 데이터를 customers 테이블에 배치 삽입 후 customer_id 목록 반환"""
    insert_cols = [
        "total_amount", "purchase_count", "avg_amount",
        "recency_days", "max_single", "visit_count",
        "avg_duration", "click_count", "cart_add",
        "review_count", "age", "tenure_months", "segment",
    ]
    # 없는 컬럼은 0으로 채움
    for col in insert_cols:
        if col not in df.columns:
            df[col] = 0

    records = [tuple(row[c] for c in insert_cols) for _, row in df.iterrows()]
    sql = """
        INSERT INTO customers
            (total_amount, purchase_count, avg_amount,
             recency_days, max_single, visit_count,
             avg_duration, click_count, cart_add,
             review_count, age, tenure_months, segment)
        VALUES %s
        RETURNING customer_id
    """
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("TRUNCATE TABLE pca_results, customers RESTART IDENTITY CASCADE")
        psycopg2.extras.execute_values(cur, sql, records, page_size=batch_size)
        ids = [row[0] for row in cur.fetchall()]
        conn.commit()
    print(f"{len(ids):,}명 고객 저장 완료")
    return ids


# ════════════════════════════════════════════════════
# 3. PCA 변환 결과 배치 삽입
# ════════════════════════════════════════════════════
def save_pca_results_batch(customer_ids, pca_values, cluster_labels,
                           anomaly_scores, model_id, threshold,
                           batch_size: int = 500):
    """PCA 분석 결과를 pca_results 테이블에 배치 삽입"""
    records = [
        (int(cid),
         int(model_id),
         json.dumps(pv.tolist()),
         int(cl),
         float(asc),
         bool(asc > threshold))
        for cid, pv, cl, asc
        in zip(customer_ids, pca_values, cluster_labels, anomaly_scores)
    ]
    sql = """
        INSERT INTO pca_results
            (customer_id, model_id, pc_values,
             cluster_label, anomaly_score, is_anomaly)
        VALUES %s
    """
    with get_conn() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(cur, sql, records, page_size=batch_size)
        conn.commit()
    print(f"{len(records):,}건 PCA 결과 저장 완료")


# ════════════════════════════════════════════════════
# 4. 분석 쿼리 실행
# ════════════════════════════════════════════════════
def run_analytics_queries():
    """저장된 PCA 결과를 다양한 관점으로 조회"""
    queries = {
        "클러스터별 고객 수 및 주요 지표": """
            SELECT
                r.cluster_label,
                COUNT(*)                             AS total_cnt,
                SUM(CASE WHEN r.is_anomaly THEN 1 ELSE 0 END) AS anomaly_cnt,
                ROUND(AVG(c.total_amount)::NUMERIC, 0)   AS avg_amount,
                ROUND(AVG(c.purchase_count)::NUMERIC, 1) AS avg_purchases,
                ROUND(AVG(c.recency_days)::NUMERIC, 1)   AS avg_recency
            FROM pca_results r
            JOIN customers c USING (customer_id)
            GROUP BY r.cluster_label
            ORDER BY r.cluster_label
        """,
        "이상치 고객 상위 10명": """
            SELECT
                c.customer_id,
                c.segment,
                ROUND(r.anomaly_score::NUMERIC, 6)   AS anomaly_score,
                ROUND(c.total_amount::NUMERIC, 0)    AS total_amount,
                ROUND(c.recency_days::NUMERIC, 1)    AS recency_days,
                c.purchase_count
            FROM pca_results r
            JOIN customers c USING (customer_id)
            WHERE r.is_anomaly = TRUE
            ORDER BY r.anomaly_score DESC
            LIMIT 10
        """,
        "세그먼트별 클러스터 분포 (교차분석)": """
            SELECT
                c.segment,
                r.cluster_label,
                COUNT(*) AS cnt
            FROM pca_results r
            JOIN customers c USING (customer_id)
            GROUP BY c.segment, r.cluster_label
            ORDER BY c.segment, r.cluster_label
        """,
        "PCA 모델 정보": """
            SELECT
                model_id,
                model_name,
                n_features_in,
                n_components,
                ROUND(total_evr * 100, 2) AS total_evr_pct,
                created_at
            FROM pca_models
            ORDER BY created_at DESC
        """,
    }
    with get_conn() as conn:
        for title, sql in queries.items():
            print(f"\n{'='*55}")
            print(f"[{title}]")
            print("=" * 55)
            df = pd.read_sql_query(sql, conn)
            print(df.to_string(index=False))


# ════════════════════════════════════════════════════
# 5. IncrementalPCA — 대용량 처리 전략
# ════════════════════════════════════════════════════
def incremental_pca_from_db(n_components: int = 10, batch_size: int = 500):
    """
    DB에서 배치 단위로 로드하여 IncrementalPCA 학습
    대용량 데이터를 메모리 효율적으로 처리
    """
    ipca   = IncrementalPCA(n_components=n_components)
    scaler = StandardScaler()
    all_batches = []

    # 1단계: 배치 수집
    with get_conn() as conn:
        cur = conn.cursor(name="fetch_cursor")   # 서버사이드 커서
        cur.execute("""
            SELECT total_amount, purchase_count, avg_amount,
                   recency_days, visit_count, avg_duration,
                   click_count, cart_add, review_count,
                   age, tenure_months
            FROM customers
            ORDER BY customer_id
        """)
        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break
            all_batches.append(np.array(rows, dtype=float))
        cur.close()

    if not all_batches:
        print("데이터가 없습니다. 먼저 고객 데이터를 삽입하세요.")
        return None, None

    X_all = np.vstack(all_batches)
    scaler.fit(X_all)   # 전체 통계 계산

    # 2단계: IncrementalPCA 배치 학습
    for batch in all_batches:
        batch_s = scaler.transform(batch)
        ipca.partial_fit(batch_s)

    print(f"\nIncrementalPCA 학습 완료")
    print(f"  주성분 수:    {n_components}개")
    print(f"  학습 샘플 수: {X_all.shape[0]:,}명")
    print(f"  총 설명 분산: {ipca.explained_variance_ratio_.sum():.2%}")
    return ipca, scaler


# ════════════════════════════════════════════════════
# 메인 실행
# ════════════════════════════════════════════════════
if __name__ == "__main__":
    # 연결 테스트
    if not test_connection():
        print("\n⚠️  DB 연결 실패. Docker 컨테이너가 실행 중인지 확인하세요.")
        print("   docker run -d --name pca-postgres \\")
        print("     -e POSTGRES_DB=analytics \\")
        print("     -e POSTGRES_USER=datauser \\")
        print("     -e POSTGRES_PASSWORD=datapass \\")
        print("     -p 5432:5432 postgres:16-alpine")
        exit(1)

    # ── 저장된 모델 로드
    try:
        pca_model  = joblib.load("models/customer_pca.joblib")
        scaler_obj = joblib.load("models/customer_scaler.joblib")
        km_model   = joblib.load("models/customer_kmeans.joblib")
        threshold  = joblib.load("models/anomaly_threshold.joblib")
        with open("models/feature_names.json", encoding="utf-8") as f:
            feature_names = json.load(f)
    except FileNotFoundError:
        print("⚠️  models/ 디렉터리에 저장된 모델이 없습니다.")
        print("   먼저 ch03/03_customer_pca.py 를 실행하세요.")
        exit(1)

    # ── 모델 메타데이터 DB 저장
    model_id = save_pca_model(
        pca_model, scaler_obj, feature_names,
        model_name="customer_pca_v1",
        description="고객 행동 30개 특성 → PCA 10차원 축소 (K-Means k=3)"
    )

    # ── 고객 데이터 생성 및 삽입 (03_customer_pca.py 의 함수 재사용)
    import sys
    sys.path.insert(0, ".")
    from ch03.customer_data_generator import generate_all_customers
    df_all = generate_all_customers()

    customer_ids = save_customers_batch(df_all)

    # ── PCA 변환 및 군집/이상치 계산
    X_raw = np.clip(df_all[[c for c in feature_names if c in df_all.columns]].values, 0, None)

    # 누락 특성 0으로 채워 shape 맞춤
    if X_raw.shape[1] < len(feature_names):
        pad = np.zeros((X_raw.shape[0], len(feature_names) - X_raw.shape[1]))
        X_raw = np.hstack([X_raw, pad])

    X_s          = scaler_obj.transform(X_raw[:, :scaler_obj.n_features_in_])
    pc_values    = pca_model.transform(X_s)
    cluster_lbls = km_model.predict(pc_values)

    X_restored   = pca_model.inverse_transform(pc_values)
    anomaly_sc   = np.mean((X_s - X_restored) ** 2, axis=1)

    # ── PCA 결과 저장
    save_pca_results_batch(customer_ids, pc_values,
                           cluster_lbls, anomaly_sc,
                           model_id, threshold)

    # ── 분석 쿼리 실행
    run_analytics_queries()

    # ── IncrementalPCA 시연
    print("\n\n[IncrementalPCA 대용량 처리 시연]")
    incremental_pca_from_db(n_components=10, batch_size=300)

    print("\n✅ 04_db_pipeline.py 완료")
