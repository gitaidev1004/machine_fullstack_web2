import pandas as pd
import joblib
import json
from db.connection import get_db_connection

MODEL     = joblib.load('model/saved/best_pipeline.joblib')
MODEL_VER = '1.0.0'


def predict_from_db(limit: int = 100) -> list:
    """DB에서 데이터 조회 → 예측 → 로그 저장"""
    query = f'''
        SELECT id, feature1, feature2, feature3
        FROM raw_data
        WHERE predicted = FALSE
        LIMIT {limit}
    '''
    with get_db_connection() as conn:
        df = pd.read_sql_query(query, conn)
        if df.empty:
            return []

        X    = df.drop('id', axis=1).values
        preds = MODEL.predict(X).tolist()

        # 예측 결과 로그 저장
        cur = conn.cursor()
        for row, pred in zip(df.itertuples(index=False), preds):
            inp = json.dumps({'id': row.id})
            cur.execute(
                'INSERT INTO prediction_log (input_json, prediction, model_ver)'
                ' VALUES (%s, %s, %s)',
                (inp, pred, MODEL_VER)
            )
        conn.commit()
        print(f'{len(preds)}건 예측 및 저장 완료')
        return preds
