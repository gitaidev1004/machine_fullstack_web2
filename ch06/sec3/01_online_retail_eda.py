# ============================================================
# Online Retail 유사 데이터 생성 및 EDA
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)
rng = np.random.RandomState(42)

PRODUCTS = {
    'P001': '화이트 하트 캔들홀더',  'P002': '빈티지 앨범 3종 세트',
    'P003': '체크무늬 런치백',        'P004': '프리미엄 머그컵',
    'P005': '주방 타이머',             'P006': '패브릭 파우치 소',
    'P007': '패브릭 파우치 대',        'P008': '스트라이프 텀블러',
    'P009': '우드 프레임 시계',        'P010': '세라믹 꽃병 소',
    'P011': '세라믹 꽃병 대',          'P012': '향기 캔들 라벤더',
    'P013': '향기 캔들 로즈',          'P014': '리넨 쿠션 커버',
    'P015': '메탈 포크&나이프',        'P016': '크리스마스 오너먼트',
    'P017': '레더 카드지갑',           'P018': '실크 스카프',
    'P019': '핸드메이드 비누 세트',    'P020': '에코백 대형',
}
PIDS = list(PRODUCTS.keys())
AFFINITY = [
    ['P001','P012','P013'],   # 캔들/향기
    ['P006','P007','P020'],   # 파우치/가방
    ['P004','P005','P008'],   # 주방/컵
    ['P010','P011','P009'],   # 홈인테리어
    ['P002','P014','P016'],   # 선물 세트
    ['P017','P018','P019'],   # 패션/뷰티
]

def generate_transaction(rng):
    basket = set()
    if rng.random() < 0.70:
        grp = AFFINITY[rng.randint(0, len(AFFINITY))]
        basket.update(rng.choice(grp, rng.randint(2, len(grp)+1), replace=False))
    basket.update(rng.choice(PIDS, rng.randint(0, 3), replace=False))
    return list(basket) if basket else [rng.choice(PIDS)]

n_trans = 25000
transactions_retail = [generate_transaction(rng) for _ in range(n_trans)]

# Invoice DataFrame
rows = []
for inv, items in enumerate(transactions_retail, 1):
    cid  = rng.randint(10000, 19999)
    ctry = rng.choice(['Korea','Japan','US','UK'], p=[0.75,0.10,0.09,0.06])
    for item in items:
        rows.append({'InvoiceNo':f'INV{inv:07d}','StockCode':item,
                      'Description':PRODUCTS[item],
                      'Quantity':int(rng.randint(1,7)),
                      'CustomerID':cid,'Country':ctry})

df_retail = pd.DataFrame(rows)
print(f"데이터: {df_retail.shape}")
print(f"거래 수: {df_retail.InvoiceNo.nunique():,}건")
print(f"상품 수: {df_retail.StockCode.nunique()}개")
print(f"고객 수: {df_retail.CustomerID.nunique():,}명")

# 상품별 판매량 Top 10
top_prods = df_retail.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)
print(f"\n상품별 판매량 Top 10:")
print(top_prods.to_string())

# 시각화
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Online Retail EDA", fontsize=12)

# 상품별 판매량
top_prods.plot(kind='barh', ax=axes[0], color='#1A237E', alpha=0.8)
axes[0].set_title("상품별 판매량 Top 10"); axes[0].set_xlabel("수량")
axes[0].grid(True, alpha=0.3, axis='x')

# 거래당 상품 수 분포
items_per_trans = df_retail.groupby('InvoiceNo')['StockCode'].count()
axes[1].hist(items_per_trans, bins=20, color='#283593', alpha=0.8, edgecolor='white')
axes[1].axvline(items_per_trans.mean(), color='red', linestyle='--',
                label=f'평균: {items_per_trans.mean():.1f}개')
axes[1].set_title("거래당 상품 수 분포"); axes[1].set_xlabel("상품 수")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("online_retail_eda.png", dpi=150)
plt.show()
print("\nEDA 저장: online_retail_eda.png")
