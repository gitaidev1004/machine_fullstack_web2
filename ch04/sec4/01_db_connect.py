# ============================================================
#  PostgreSQL 연결 설정
# ============================================================
import psycopg2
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
    except psycopg2.OperationalError as e:
        print(f"[오류] DB 연결 실패: {e}")
        raise
    finally:
        if conn and not conn.closed:
            conn.close()

def test_connection():
    print("PostgreSQL 연결 테스트 중...")
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT version();")
        print(f"  연결 성공! {cur.fetchone()[0][:60]}")

if __name__ == "__main__":
    test_connection()
