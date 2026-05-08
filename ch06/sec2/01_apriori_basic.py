# ============================================================
#  Apriori 기본 실습 + 규칙 생성
# ============================================================
import numpy as np
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# 장바구니 예시 데이터
dataset = [
    ['빵', '버터', '우유'],
    ['빵', '기저귀', '맥주', '달걀'],
    ['우유', '기저귀', '맥주', '콜라'],
    ['빵', '우유', '기저귀', '맥주'],
    ['빵', '우유', '기저귀', '콜라'],
]

# TransactionEncoder: 리스트 → 불리언 행렬
te = TransactionEncoder()
te_array = te.fit(dataset).transform(dataset)
df_enc   = pd.DataFrame(te_array, columns=te.columns_)

print("One-Hot 인코딩 결과:")
print(df_enc.astype(int).to_string())

# ── Apriori 빈발 항목집합 ─────────────────────
freq_items = apriori(df_enc, min_support=0.4, use_colnames=True, max_len=None)
freq_items['length'] = freq_items['itemsets'].apply(len)
freq_items = freq_items.sort_values('support', ascending=False)

print(f"\n빈발 항목집합 (min_support=0.4): {len(freq_items)}개")
print(freq_items.to_string(index=False))

# ── 연관 규칙 생성 ────────────────────────────
rules = association_rules(
    freq_items, metric='lift',
    min_threshold=1.0,
    num_itemsets=len(freq_items)
)
rules = rules.sort_values('lift', ascending=False)
cols  = ['antecedents','consequents','support','confidence','lift']

print(f"\n연관 규칙 (Lift≥1.0): {len(rules)}개")
print(rules[cols].to_string(index=False))

# ── 다양한 필터링 ─────────────────────────────
print("\n[기저귀를 구매 시 추천 규칙]")
diaper_rules = rules[rules['antecedents'].apply(lambda x: '기저귀' in x)]
print(diaper_rules[cols].to_string(index=False))
