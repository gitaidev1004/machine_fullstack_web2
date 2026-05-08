# ============================================================
# House Prices 회귀 (로그변환 + 특성공학)
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)
n = 1460

# House Prices 유사 합성 데이터
df_house = pd.DataFrame({
    "LotArea":      np.random.lognormal(9.0, 0.5, n).astype(int),
    "YearBuilt":    np.random.randint(1900, 2010, n),
    "YearRemodAdd": np.random.randint(1950, 2010, n),
    "TotalBsmtSF":  np.abs(np.random.normal(1050, 440, n)).astype(int),
    "GrLivArea":    np.abs(np.random.normal(1515, 525, n)).astype(int),
    "FullBath":     np.random.choice([0,1,2,3], n, p=[0.01,0.30,0.54,0.15]),
    "BedroomAbvGr": np.random.choice([1,2,3,4,5], n, p=[0.01,0.12,0.47,0.30,0.10]),
    "GarageCars":   np.random.choice([0,1,2,3], n, p=[0.05,0.30,0.55,0.10]),
    "GarageArea":   np.abs(np.random.normal(472, 215, n)).astype(int),
    "Neighborhood": np.random.choice(["NAmes","OldTown","Edwards","CollgCr","NridgHt"], n),
    "ExterQual":    np.random.choice(["Ex","Gd","TA","Fa"], n, p=[0.09,0.34,0.54,0.03]),
    "KitchenQual":  np.random.choice(["Ex","Gd","TA","Fa"], n, p=[0.07,0.39,0.50,0.04]),
})
# 결측치 삽입
df_house.loc[np.random.choice(n, 50, replace=False), "GarageArea"] = np.nan

# 가격 생성
noise = np.random.normal(0, 0.1, n)
log_price = (10.0 + 0.0001*df_house["LotArea"]
             + 0.001*df_house["GrLivArea"]
             + 0.15*df_house["FullBath"]
             + 0.1*df_house["GarageCars"] + noise)
df_house["SalePrice"] = np.exp(log_price).astype(int)

print(f"데이터: {df_house.shape}  결측치: {df_house.isnull().sum().sum()}")

# ── 전처리 ────────────────────────────────────
def preprocess(df):
    df = df.copy()
    # 결측치: 수치형=중앙값, 범주형=최빈값
    for col in df.select_dtypes(include=[np.number]).columns:
        if col != "SalePrice": df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include="object").columns:
        df[col].fillna(df[col].mode()[0], inplace=True)
    # 특성 공학
    df["HouseAge"]    = 2024 - df["YearBuilt"]
    df["TotalSF"]     = df["TotalBsmtSF"] + df["GrLivArea"]
    df["LotAreaLog"]  = np.log1p(df["LotArea"])
    # 범주형 인코딩
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col].astype(str))
    return df

df_p = preprocess(df_house)
X    = df_p.drop("SalePrice", axis=1).values
y    = np.log1p(df_p["SalePrice"].values)   # 로그 변환

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
X_tr2, X_val, y_tr2, y_val = train_test_split(X_tr, y_tr, test_size=0.15, random_state=42)

# ── XGBoost + LightGBM 비교 ───────────────────
def eval_model(model, X_te, y_te, name):
    yp        = model.predict(X_te)
    rmse_log  = np.sqrt(mean_squared_error(y_te, yp))
    rmse_price= np.sqrt(mean_squared_error(np.expm1(y_te), np.expm1(yp)))
    r2        = r2_score(y_te, yp)
    print(f"[{name}]  RMSE(log)={rmse_log:.5f}  RMSE($)={rmse_price:,.0f}  R²={r2:.4f}")

xgb_reg = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=5,
                             subsample=0.8, colsample_bytree=0.8,
                             eval_metric="rmse", early_stopping_rounds=50,
                             random_state=42, n_jobs=-1, verbosity=0)
xgb_reg.fit(X_tr2, y_tr2, eval_set=[(X_val, y_val)], verbose=False)

lgb_reg = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.05, num_leaves=31,
                              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
                              lambda_l1=0.1, lambda_l2=1.0, verbose=-1, random_state=42, n_jobs=-1)
lgb_reg.fit(X_tr2, y_tr2, eval_set=[(X_val, y_val)], eval_metric="rmse",
            callbacks=[lgb.early_stopping(50, verbose=False)])

eval_model(xgb_reg, X_te, y_te, "XGBoost")
eval_model(lgb_reg, X_te, y_te, "LightGBM")

# 가격 분포 시각화
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df_house["SalePrice"], bins=50, color="#E65100", alpha=0.8, edgecolor="white")
axes[0].set_title("SalePrice 분포 (로그 변환 전)")
axes[1].hist(y, bins=50, color="#BF360C", alpha=0.8, edgecolor="white")
axes[1].set_title("log(SalePrice) 분포 (로그 변환 후)")
plt.tight_layout(); plt.savefig("house_price_dist.png", dpi=150); plt.show()
