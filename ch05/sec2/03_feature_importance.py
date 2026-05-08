# ============================================================
# Feature Importance 3종 (weight/gain/cover)
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

np.random.seed(42)
X, y = make_classification(n_samples=3000, n_features=20, n_informative=10,
                            n_redundant=5, random_state=42)
feature_names = [f"feature_{i:02d}" for i in range(20)]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

xgb_model = xgb.XGBClassifier(n_estimators=200, learning_rate=0.05,
                                max_depth=5, subsample=0.8, colsample_bytree=0.8,
                                eval_metric="auc", random_state=42, n_jobs=-1,
                                verbosity=0)
xgb_model.fit(X_train, y_train, verbose=False)

# 3종 중요도 추출
imp_types = ["weight", "gain", "cover"]
colors    = ["#E65100", "#BF360C", "#FF6D00"]

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle("XGBoost Feature Importance — 3가지 방식 비교", fontsize=12)

for ax, imp_type, color in zip(axes, imp_types, colors):
    scores = xgb_model.get_booster().get_score(importance_type=imp_type)
    # feature 이름 매핑 (f0→feature_00 등)
    score_dict = {}
    for k, v in scores.items():
        try:
            idx = int(k[1:])
            score_dict[feature_names[idx]] = v
        except (ValueError, IndexError):
            score_dict[k] = v

    df_imp = pd.DataFrame.from_dict(score_dict, orient="index",
                                     columns=["importance"])
    df_imp = df_imp.sort_values("importance", ascending=False).head(15)

    ax.barh(df_imp.index[::-1], df_imp["importance"][::-1],
            color=color, alpha=0.85)
    ax.set_xlabel(f"{imp_type} 점수")
    ax.set_title(f"{imp_type.upper()} 방식")
    ax.grid(True, alpha=0.3, axis="x")

plt.tight_layout()
plt.savefig("xgb_feature_importance.png", dpi=150)
plt.show()
print("그래프 저장: xgb_feature_importance.png")
