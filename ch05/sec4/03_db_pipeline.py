# ============================================================
# LightGBM + Optuna 하이퍼파라미터 최적화
# ============================================================
import pandas as pd
import numpy as np
import psycopg2, joblib, os
from contextlib import contextmanager
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                      cross_val_score)
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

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


def load_purchase_data():
    query = """
        SELECT
            cf.total_orders, cf.total_spent, cf.avg_order_value,
            cf.days_since_last_order, cf.orders_last_30d, cf.orders_last_90d,
            cf.page_views_7d, cf.cart_adds_7d,
            cf.email_opens_30d, cf.email_clicks_30d,
            cf.recency_score, cf.frequency_score, cf.monetary_score,
            cf.fav_category,
            c.membership_tier, c.gender, c.age_group, c.region,
            cf.orders_last_30d::float / NULLIF(cf.orders_last_90d,0) AS order_rate,
            cf.email_clicks_30d::float / NULLIF(cf.email_opens_30d,0) AS email_ctr,
            cf.cart_adds_7d::float / NULLIF(cf.page_views_7d,0)       AS cart_rate,
            cf.recency_score + cf.frequency_score + cf.monetary_score  AS rfm_total,
            LOG(cf.total_spent + 1)                                    AS log_spent,
            cf.will_purchase_30d::int AS target
        FROM customer_features cf
        JOIN customers_ecom c USING (customer_id)
        WHERE cf.will_purchase_30d IS NOT NULL
        ORDER BY cf.customer_id
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(query, conn)
    df.fillna(0, inplace=True)
    print(f"로드: {len(df):,}행  구매율: {df['target'].mean()*100:.1f}%")
    return df


def train_purchase_model():
    df = load_purchase_data()
    cat_cols = ["fav_category","membership_tier","gender","age_group","region"]
    le_dict  = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    feat_cols = [c for c in df.columns if c != "target"]
    X = df[feat_cols].values
    y = df["target"].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr2, X_val, y_tr2, y_val = train_test_split(
        X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=42)

    # ── 기본 LightGBM ─────────────────────────
    base_model = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=63,
        is_unbalance=True, verbose=-1, random_state=42, n_jobs=-1,
    )
    base_model.fit(X_tr2, y_tr2, eval_set=[(X_val, y_val)], eval_metric="auc",
                   callbacks=[lgb.early_stopping(50, verbose=False),
                               lgb.log_evaluation(100)])
    yp    = base_model.predict(X_te)
    yprob = base_model.predict_proba(X_te)[:,1]
    print(f"\n[기본 LightGBM]")
    print(f"  AUC   : {roc_auc_score(y_te, yprob):.4f}")
    print(f"  F1    : {f1_score(y_te, yp):.4f}")
    print(f"  Recall: {recall_score(y_te, yp):.4f}")

    # ── Optuna 최적화 ─────────────────────────
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = {
                "n_estimators":       trial.suggest_int("n_estimators", 100, 500),
                "learning_rate":      trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves":         trial.suggest_int("num_leaves", 20, 150),
                "max_depth":          trial.suggest_int("max_depth", 3, 10),
                "min_data_in_leaf":   trial.suggest_int("min_data_in_leaf", 10, 100),
                "feature_fraction":   trial.suggest_float("feature_fraction", 0.5, 1.0),
                "bagging_fraction":   trial.suggest_float("bagging_fraction", 0.5, 1.0),
                "lambda_l1":          trial.suggest_float("lambda_l1", 0, 1),
                "lambda_l2":          trial.suggest_float("lambda_l2", 0, 10),
            }
            m    = lgb.LGBMClassifier(**params, is_unbalance=True, verbose=-1,
                                       random_state=42, n_jobs=-1)
            cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            sc   = cross_val_score(m, np.vstack([X_tr2, X_val]),
                                    np.hstack([y_tr2, y_val]),
                                    cv=cv, scoring="roc_auc", n_jobs=-1)
            return sc.mean()

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=30, timeout=120, show_progress_bar=True)
        print(f"\n최적 AUC    : {study.best_value:.4f}")
        print(f"최적 파라미터: {study.best_params}")
        best_params = study.best_params
    except ImportError:
        print("\noptuna 미설치. 기본 파라미터로 진행합니다.")
        best_params = {"n_estimators":200, "learning_rate":0.05, "num_leaves":63}

    # 최종 모델
    final_model = lgb.LGBMClassifier(**best_params, is_unbalance=True,
                                      verbose=-1, random_state=42, n_jobs=-1)
    final_model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], eval_metric="auc",
                    callbacks=[lgb.early_stopping(50, verbose=False)])
    yp_f    = final_model.predict(X_te)
    yprob_f = final_model.predict_proba(X_te)[:,1]
    print(f"\n[최종 모델]  AUC={roc_auc_score(y_te, yprob_f):.4f}  "
          f"F1={f1_score(y_te, yp_f):.4f}")

    # 모델 저장
    os.makedirs("models", exist_ok=True)
    fi = dict(zip(feat_cols, final_model.feature_importances_))
    artifact = {
        "model": final_model, "feat_cols": feat_cols,
        "le_dict": le_dict, "cat_cols": cat_cols,
        "model_version": "v1.0",
        "test_auc": float(roc_auc_score(y_te, yprob_f)),
        "feature_importance": fi,
    }
    joblib.dump(artifact, "models/purchase_lgb_v1.joblib", compress=3)
    print("모델 저장: models/purchase_lgb_v1.joblib")
    return final_model


if __name__ == "__main__":
    train_purchase_model()
