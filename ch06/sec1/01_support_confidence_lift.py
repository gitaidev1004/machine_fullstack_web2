# ============================================================
# Support · Confidence · Lift 직접 계산
# ============================================================
import numpy as np

print("=" * 60)
print("연관 규칙 세 가지 핵심 지표 직접 계산")
print("=" * 60)

# 5개 거래 예시
transactions = [
    frozenset(['빵', '버터', '우유']),
    frozenset(['빵', '기저귀', '맥주', '달걀']),
    frozenset(['우유', '기저귀', '맥주', '콜라']),
    frozenset(['빵', '우유', '기저귀', '맥주']),
    frozenset(['빵', '우유', '기저귀', '콜라']),
]
n = len(transactions)

print(f"\n총 거래 수: {n}건")
for i, t in enumerate(transactions, 1):
    print(f"  거래 {i}: {sorted(t)}")


def support(itemset, transactions):
    count = sum(1 for t in transactions if itemset.issubset(t))
    return count / len(transactions)


def confidence(ant, con, transactions):
    sup_both = support(ant | con, transactions)
    sup_ant  = support(ant, transactions)
    return sup_both / sup_ant if sup_ant > 0 else 0


def lift(ant, con, transactions):
    conf    = confidence(ant, con, transactions)
    sup_con = support(con, transactions)
    return conf / sup_con if sup_con > 0 else 0


# 규칙 평가
rules_to_test = [
    (frozenset(['기저귀']),     frozenset(['맥주'])),
    (frozenset(['빵']),         frozenset(['우유'])),
    (frozenset(['빵', '우유']), frozenset(['기저귀'])),
    (frozenset(['맥주']),       frozenset(['기저귀'])),
]

print(f"\n{'규칙':30s} | {'Support':>9} | {'Confidence':>12} | {'Lift':>8}")
print("-" * 70)
for ant, con in rules_to_test:
    sup  = support(ant | con, transactions)
    conf = confidence(ant, con, transactions)
    lft  = lift(ant, con, transactions)
    rule = f"{{{', '.join(sorted(ant))}}} → {{{', '.join(sorted(con))}}}"
    print(f"{rule:30s} | {sup:9.4f} | {conf:12.4f} | {lft:8.4f}")

print("\n[해석]")
print("  {기저귀}→{맥주}: Lift=1.25 → 진짜 연관! 기저귀 살 때 맥주 추천")
print("  {빵}→{우유}: Lift≈0.94 → 독립적. 실제 연관 없음")
print("  {맥주}→{기저귀}: Confidence=1.0, Lift=1.25 → 매우 강한 연관")

# Lift 해석 기준
print("\n" + "=" * 50)
print("Lift 해석 기준")
print("=" * 50)
print("  Lift > 1  : 양의 연관 (X가 Y 구매를 촉진)")
print("  Lift = 1  : 독립 (X와 Y는 무관)")
print("  Lift < 1  : 음의 연관 (X가 Y 구매를 억제)")
