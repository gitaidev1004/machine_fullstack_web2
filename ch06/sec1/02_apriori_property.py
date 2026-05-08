# ============================================================
# Apriori 반단조성(Anti-Monotone) 시뮬레이션
# ============================================================
import numpy as np
from itertools import combinations

print("=" * 55)
print("Apriori 반단조성 시뮬레이션")
print("=" * 55)

# 예시 거래 (10개)
np.random.seed(42)
items = ['우유','빵','버터','맥주','기저귀','콜라','계란','치킨']
transactions = []
for _ in range(20):
    n = np.random.randint(2, 6)
    t = frozenset(np.random.choice(items, n, replace=False))
    transactions.append(t)

n = len(transactions)
min_support = 0.3


def get_support(itemset):
    return sum(1 for t in transactions if itemset.issubset(t)) / n


# 1-항목집합 Support 계산
single_items = {frozenset([item]): get_support(frozenset([item])) for item in items}
frequent_1 = {k: v for k, v in single_items.items() if v >= min_support}

print(f"\nmin_support = {min_support}")
print(f"\n1-항목집합 Support:")
for itemset, sup in sorted(single_items.items(), key=lambda x: -x[1]):
    flag = "✓ 빈발" if sup >= min_support else "✗ 비빈발"
    print(f"  {str(set(itemset)):20s}: {sup:.3f}  {flag}")

# 2-항목집합: Apriori Prune
print(f"\n2-항목집합 후보 생성 및 가지치기:")
freq_items_list = [list(k)[0] for k in frequent_1.keys()]
pruned, kept = 0, 0
for a, b in combinations(freq_items_list, 2):
    pair = frozenset([a, b])
    sup  = get_support(pair)
    if sup >= min_support:
        print(f"  {{{a}, {b}:12s}}: Support={sup:.3f}  ✓ 빈발")
        kept += 1
    else:
        pruned += 1

print(f"\n빈발 2-항목집합: {kept}개  (비빈발로 가지치기: {pruned}개)")
print(f"\n→ Apriori 속성: 비빈발 집합의 상위집합은 탐색 불필요")
print(f"  이를 통해 탐색 공간을 지수적으로 줄임")
