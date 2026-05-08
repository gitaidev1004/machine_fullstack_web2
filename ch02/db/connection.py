"""
db/connection.py
PostgreSQL 연결 컨텍스트 매니저

2장 나이브 베이즈 — 스팸 분류 시스템
"""

import os
import psycopg2
import psycopg2.extras
from contextlib import contextmanager
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "host":     os.getenv("DB_HOST", "localhost"),
    "port":     int(os.getenv("DB_PORT", 5432)),
    "database": os.getenv("DB_NAME", "mldb"),
    "user":     os.getenv("DB_USER", "mluser"),
    "password": os.getenv("DB_PASS", "mlpassword"),
}


@contextmanager
def get_conn():
    """
    PostgreSQL 연결 컨텍스트 매니저

    사용 예시:
        with get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1")
    """
    conn = None
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        yield conn
    except psycopg2.Error as e:
        if conn:
            conn.rollback()
        print(f"[DB 오류] {e}")
        raise
    finally:
        if conn and not conn.closed:
            conn.close()


def test_connection():
    """DB 연결 테스트"""
    try:
        with get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT version();")
            version = cur.fetchone()[0]
            print(f"[DB 연결 성공]\n  {version}")
            return True
    except Exception as e:
        print(f"[DB 연결 실패] {e}")
        print("  .env 파일의 DB 접속 정보를 확인하세요.")
        return False


if __name__ == "__main__":
    test_connection()
