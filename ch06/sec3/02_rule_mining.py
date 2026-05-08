# ============================================================
# FP-Growth 규칙 발굴 + 필터링 + 분석
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

np.random.seed(42)
rng = np.random.RandomState(42)

PRODUCTS = {
    'P001':'화이트 하트 캔들홀더','P002':'빈티지 앨범 3종 세트',
    'P003':'체크무늬 런치백','P004':'프리미엄 머그컵',
    'P005':'주방 타이머','P006':'패브릭 파우치 소',
    'P007':'패브릭 파우치 대','P008':'스트라이프 텀블러',
    'P009':'우드 프레임 시계','P010':'세라믹 꽃병 소',
    'P011':'세라믹 꽃병 대','P012':'향기 캔들 라벤더',
    'P013':'향기 캔들 로즈','P014':'리넨 쿠션 커버',
    'P015':'메탈 포크&나이프','P016':'크리스마스 오너먼트',
    'P017':'레더 카드지갑','P018':'실크 스카프',
    'P019':'핸드메이드 비누 세트','P020':'에코백 대형',
}
PIDS = list(PRODUCTS.keys())
AFFINITY = [
    ['P001','P012','P013'],['P006','P007','P020'],
    ['P004','P005','P008'],['P010','P011','P009'],
    ['P002','P014','P016'],['P017','P018','P019'],
]

def gen_tx(rng):
    b = set()
    if rng.random() < 0.70:
        g = AFFINITY[rng.randint(0, len(AFFINITY))]
        b.update(rng.choice(g, rng.randint(2, len(g)+1), replace=False))
    b.update(rng.choice(PIDS, rng.randint(0, 3), replace=False))
    return list(b) if b else [rng.choice(PIDS)]

transactions = [gen_tx(rng) for _ in range(25000)]

# One-Hot 인코딩
te     = TransactionEncoder()
df_enc = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)

# FP-Growth
freq_items = fpgrowth(df_enc, min_support=0.03, use_colnames=True, max_len=3)
freq_items['length'] = freq_items['itemsets'].apply(len)
print(f"빈발 항목집합: {len(freq_items)}개")
print(f"길이별: {freq_items.length.value_counts().sort_index().to_dict()}")

# 연관 규칙 생성 및 필터링
rules = association_rules(freq_items, metric='lift', min_threshold=1.2,
                           num_itemsets=len(freq_items))
quality_rules = rules[(rules['confidence'] >= 0.4) & (rules['support'] >= 0.03)].copy()
quality_rules = quality_rules.sort_values('lift', ascending=False)
print(f"품질 규칙: {len(quality_rules)}개  (Lift≥1.2, Confidence≥0.4)")

# Lift 구간별 분포
bins   = [0, 1.0, 1.2, 1.5, 2.0, 3.0, float('inf')]
labels = ['<1.0','1.0~1.2','1.2~1.5','1.5~2.0','2.0~3.0','>3.0']
rules['lift_bin'] = pd.cut(rules['lift'], bins=bins, labels=labels)
print("\nLift 구간별 규칙 수:")
print(rules['lift_bin'].value_counts().sort_index())

# 비즈니스 활용 가능한 규칙 Top 5
print("\n[비즈니스 활용 규칙 Top 5]")
print("=" * 60)
for _, row in quality_rules.head(5).iterrows():
    ant_names = [PRODUCTS.get(p,p) for p in row['antecedents']]
    con_names = [PRODUCTS.get(p,p) for p in row['consequents']]
    print(f"구매 상품  : {', '.join(ant_names)}")
    print(f"→ 추천 상품: {', '.join(con_names)}")
    print(f"   Confidence={row['confidence']*100:.1f}%  Lift={row['lift']:.2f}")
    print("-" * 60)

# 파라미터 민감도 히트맵
min_sups  = [0.01, 0.02, 0.03, 0.05, 0.10]
min_confs = [0.2,  0.3,  0.4,  0.5,  0.6]
matrix    = np.zeros((len(min_sups), len(min_confs)))
for i, ms in enumerate(min_sups):
    fr = fpgrowth(df_enc, min_support=ms, use_colnames=True)
    for j, mc in enumerate(min_confs):
        try:
            r = association_rules(fr, metric='confidence', min_threshold=mc,
                                   num_itemsets=len(fr))
            matrix[i,j] = len(r[r['lift']>=1.0])
        except Exception:
            matrix[i,j] = 0

plt.figure(figsize=(8, 5))
sns.heatmap(matrix, xticklabels=min_confs, yticklabels=min_sups,
            annot=True, fmt='g', cmap='YlOrRd_r',
            cbar_kws={'label':'규칙 수'})
plt.xlabel('min_confidence'); plt.ylabel('min_support')
plt.title('파라미터별 연관 규칙 수')
plt.tight_layout()
plt.savefig('param_sensitivity.png', dpi=150)
plt.show()
print("\n그래프 저장: param_sensitivity.png")
