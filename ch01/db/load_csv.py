import pandas as pd
import psycopg2.extras
from db.connection import get_db_connection

def load_csv_to_db(csv_path: str, table: str, batch_size: int = 500):
    """CSV → PostgreSQL 배치 삽입"""
    df = pd.read_csv(csv_path)
    cols = ', '.join(df.columns)
    placeholders = ', '.join(['%s'] * len(df.columns))
    sql = f'INSERT INTO {table} ({cols}) VALUES %s'

    records = [tuple(row) for row in df.itertuples(index=False)]

    with get_db_connection() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_values(
            cur, sql, records, page_size=batch_size
        )
        conn.commit()
        print(f'{len(records)}개 행 삽입 완료')

if __name__ == '__main__':
    load_csv_to_db('data/raw/sample.csv', 'my_table')
