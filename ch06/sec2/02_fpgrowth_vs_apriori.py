# ============================================================
# FP-Growth vs Apriori 속도 비교
# ============================================================
import numpy as np
import pandas as pd
import time
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

np.random.seed(42)
items = ['우유','빵','버터','맥주','기저귀','콜라','계란','치킨',
         '과자','음료수','화장지','샴푸','치약','세제','비누',
         '커피','주스','라면','소시지','요구르트']

# 1000개 거래 생성
transactions = []
for _ in range(1000):
    n = np.random.randint(2, 8)
    t = list(np.random.choice(items, n, replace=False))
    transactions.append(t)

te     = TransactionEncoder()
df_enc = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)

min_sup = 0.05
print(f"데이터: 1,000 거래, {len(items)}개 상품, min_support={min_sup}")

# Apriori 속도 측정
t0 = time.time()
freq_ap = apriori(df_enc, min_support=min_sup, use_colnames=True)
t_ap    = time.time() - t0

# FP-Growth 속도 측정
t0 = time.time()
freq_fp = fpgrowth(df_enc, min_support=min_sup, use_colnames=True)
t_fp    = time.time() - t0

print(f"\nApriori  : {t_ap:.3f}초  빈발집합 {len(freq_ap)}개")
print(f"FP-Growth: {t_fp:.3f}초  빈발집합 {len(freq_fp)}개")
print(f"FP-Growth가 {t_ap/max(t_fp,0.001):.1f}배 빠름")

# 결과 동일성 검증
sorted_ap = sorted([tuple(sorted(s)) for s in freq_ap['itemsets']])
sorted_fp = sorted([tuple(sorted(s)) for s in freq_fp['itemsets']])
print(f"결과 동일 여부: {sorted_ap == sorted_fp}")

# 연관 규칙 생성
rules_fp = association_rules(freq_fp, metric='lift', min_threshold=1.2,
                              num_itemsets=len(freq_fp))
rules_fp = rules_fp[rules_fp['confidence'] >= 0.4]

print(f"\n품질 규칙 수: {len(rules_fp)}개  (Lift≥1.2, Confidence≥0.4)")
print(f"\nTop 5 규칙 (Lift 기준):")
cols = ['antecedents','consequents','support','confidence','lift']
print(rules_fp.sort_values('lift', ascending=False)[cols].head(5).to_string(index=False))

# min_support 파라미터 민감도
print(f"\n{'min_support':>12} | {'빈발집합':>10} | {'규칙수(Lift≥1.2)':>16}")
print("-" * 45)
for ms in [0.01, 0.02, 0.05, 0.10, 0.20]:
    freq = fpgrowth(df_enc, min_support=ms, use_colnames=True)
    try:
        r = association_rules(freq, metric='lift', min_threshold=1.2,
                               num_itemsets=len(freq))
        n_rules = len(r)
    except Exception:
        n_rules = 0
    print(f"{ms:>12.2f} | {len(freq):>10} | {n_rules:>16}")
