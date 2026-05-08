# ============================================================
# 규칙 시각화 (산점도 + 네트워크 그래프)
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

np.random.seed(42)
items = ['우유','빵','버터','맥주','기저귀','콜라','계란','치킨',
         '과자','음료수','화장지','샴푸','치약','세제','비누',
         '커피','주스','라면','소시지','요구르트']

transactions = []
for _ in range(1000):
    n = np.random.randint(2, 8)
    transactions.append(list(np.random.choice(items, n, replace=False)))

te     = TransactionEncoder()
df_enc = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)
freq   = fpgrowth(df_enc, min_support=0.05, use_colnames=True)
rules  = association_rules(freq, metric='lift', min_threshold=1.0,
                            num_itemsets=len(freq))
rules  = rules[rules['confidence'] >= 0.3].copy()

print(f"전체 규칙: {len(rules)}개")

# ── Support vs Confidence 산점도 ──────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sc = axes[0].scatter(rules['support'], rules['confidence'],
                      c=rules['lift'], cmap='YlOrRd',
                      alpha=0.7, s=rules['lift']*20)
plt.colorbar(sc, ax=axes[0], label='Lift')
axes[0].axhline(y=0.5, color='blue', linestyle='--', alpha=0.5, label='Confidence=0.5')
axes[0].axvline(x=0.1, color='green', linestyle='--', alpha=0.5, label='Support=0.1')
axes[0].set_xlabel('Support'); axes[0].set_ylabel('Confidence')
axes[0].set_title('Support vs Confidence\n(점 크기/색 = Lift)')
axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

# Lift 분포 히스토그램
axes[1].hist(rules['lift'], bins=30, color='#1A237E', alpha=0.8, edgecolor='white')
axes[1].axvline(x=1.0, color='red', linestyle='--', lw=2, label='Lift=1 (독립)')
axes[1].axvline(x=rules['lift'].mean(), color='orange', linestyle='--',
                label=f"평균={rules['lift'].mean():.2f}")
axes[1].set_xlabel('Lift'); axes[1].set_ylabel('규칙 수')
axes[1].set_title('Lift 분포'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('rules_distribution.png', dpi=150)
plt.show()

# ── 네트워크 그래프 ───────────────────────────
top_rules = rules.sort_values('lift', ascending=False).head(20)
G = nx.DiGraph()
for _, row in top_rules.iterrows():
    ant = list(row['antecedents'])[0] if len(row['antecedents'])==1 else str(set(row['antecedents']))
    con = list(row['consequents'])[0]
    G.add_edge(ant, con, weight=row['lift'])

plt.figure(figsize=(10, 7))
pos = nx.spring_layout(G, k=2.5, seed=42)
edge_w = [G[u][v]['weight'] for u,v in G.edges()]
nx.draw_networkx_nodes(G, pos, node_color='#1A237E', node_size=1200, alpha=0.9)
nx.draw_networkx_labels(G, pos, font_color='white', font_size=9)
nx.draw_networkx_edges(G, pos, edge_color='#9E9E9E',
                        width=[w*0.8 for w in edge_w], alpha=0.7,
                        arrows=True, arrowsize=20)
plt.title('연관 규칙 네트워크 (화살표=규칙 방향, 굵기=Lift)')
plt.axis('off')
plt.tight_layout()
plt.savefig('rules_network.png', dpi=150)
plt.show()
print("그래프 저장: rules_distribution.png, rules_network.png")
