"""
app/services/db_service.py
DB 조회 서비스 — PostgreSQL 분석 결과 조회
"""

import os
import psycopg2
import psycopg2.extras
import pandas as pd
from contextlib import contextmanager
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", 5432)),
    "database": os.getenv("DB_NAME", "analytics"),
    "user":     os.getenv("DB_USER", "datauser"),
    "password": os.getenv("DB_PASS", "datapass"),
}


@contextmanager
def get_conn():
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    finally:
        if conn and not conn.closed:
            conn.close()


async def get_cluster_stats() -> list:
    """클러스터별 고객 통계 조회"""
    sql = """
        SELECT
            cluster_label,
            total_customers,
            anomaly_count,
            avg_total_amount,
            avg_purchase_count,
            avg_recency_days,
            anomaly_rate_pct
        FROM v_cluster_summary
        ORDER BY cluster_label
    """
    try:
        with get_conn() as conn:
            df = pd.read_sql_query(sql, conn)
        return df.to_dict(orient="records")
    except Exception as e:
        return [{"error": str(e)}]


async def get_anomaly_customers(limit: int = 20) -> list:
    """이상치 고객 목록 조회"""
    sql = f"""
        SELECT *
        FROM v_anomaly_customers
        LIMIT {int(limit)}
    """
    try:
        with get_conn() as conn:
            df = pd.read_sql_query(sql, conn)
        return df.to_dict(orient="records")
    except Exception as e:
        return [{"error": str(e)}]


async def get_dashboard_stats() -> dict:
    """대시보드 통합 통계"""
    try:
        with get_conn() as conn:
            # 총 고객 수
            df_total = pd.read_sql_query(
                "SELECT COUNT(*) AS cnt FROM customers", conn)
            total = int(df_total["cnt"].iloc[0])

            # 이상치 수
            df_anom = pd.read_sql_query(
                "SELECT COUNT(*) AS cnt FROM pca_results WHERE is_anomaly=TRUE", conn)
            anom = int(df_anom["cnt"].iloc[0])

            # 클러스터 통계
            df_cluster = pd.read_sql_query(
                "SELECT * FROM v_cluster_summary ORDER BY cluster_label", conn)

            # PCA 모델 EVR 정보 (Scree plot용)
            df_model = pd.read_sql_query(
                "SELECT evr_per_comp FROM pca_models "
                "ORDER BY created_at DESC LIMIT 1", conn)

        evr_list = []
        if not df_model.empty:
            import json
            evr_list = json.loads(df_model["evr_per_comp"].iloc[0])

        return {
            "total_customers": total,
            "anomaly_count":   anom,
            "cluster_stats":   df_cluster.to_dict(orient="records"),
            "evr_chart_data": {
                "labels": [f"PC{i+1}" for i in range(len(evr_list))],
                "evr":    [round(v * 100, 2) for v in evr_list],
                "cumevr": [round(sum(evr_list[:i+1]) * 100, 2)
                           for i in range(len(evr_list))],
            },
        }
    except Exception as e:
        return {"error": str(e), "total_customers": 0, "anomaly_count": 0,
                "cluster_stats": [], "evr_chart_data": {}}
