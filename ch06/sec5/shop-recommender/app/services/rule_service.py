# ============================================================
# 연관 규칙 서비스: app/services/rule_service.py
# ============================================================
import joblib
from pathlib import Path

CACHE = {}


def load_rules(version: str = "v1.0"):
    if version not in CACHE:
        p = Path(f"models/assoc_rules_{version}.joblib")
        if not p.exists():
            raise FileNotFoundError(
                f"모델 없음: {p}\n"
                "section_8_4/03_db_pipeline.py 를 먼저 실행하세요."
            )
        CACHE[version] = joblib.load(p)
    return CACHE[version]


def get_recommendations(product_ids: list, top_n: int = 5,
                         min_confidence: float = 0.3,
                         min_lift: float = 1.0,
                         version: str = "v1.0") -> list:
    art      = load_rules(version)
    rules    = art["rules"]
    products = art["products"]

    input_set  = frozenset(product_ids)
    candidates = {}

    for _, row in rules.iterrows():
        ant = frozenset(row['antecedents'])
        con = frozenset(row['consequents'])
        if not ant.issubset(input_set): continue
        new_items = con - input_set
        if not new_items: continue
        if row['confidence'] < min_confidence or row['lift'] < min_lift: continue

        for item in new_items:
            if item not in candidates or row['lift'] > candidates[item]['lift']:
                candidates[item] = {
                    'confidence': row['confidence'],
                    'lift':       row['lift'],
                    'support':    row['support'],
                    'from_rule':  list(ant),
                }

    sorted_cands = sorted(candidates.items(), key=lambda x: -x[1]['lift'])[:top_n]

    result = []
    for pid, info in sorted_cands:
        from_names = [products.get(p, p) for p in info['from_rule']]
        reason = (f"'{', '.join(from_names)}' 구매 고객의 "
                  f"{info['confidence']*100:.0f}%가 함께 구매")
        result.append({
            'product_id':   pid,
            'product_name': products.get(pid, pid),
            'confidence':   round(float(info['confidence']), 4),
            'lift':         round(float(info['lift']),       4),
            'support':      round(float(info['support']),    4),
            'reason':       reason,
        })
    return result


def get_top_rules(n: int = 20, metric: str = "lift", version: str = "v1.0") -> list:
    art      = load_rules(version)
    rules    = art["rules"]
    products = art["products"]
    top      = rules.sort_values(metric, ascending=False).head(n)
    return [{
        'antecedents': [products.get(p, p) for p in row['antecedents']],
        'consequents': [products.get(p, p) for p in row['consequents']],
        'support':    round(float(row['support']),    4),
        'confidence': round(float(row['confidence']), 4),
        'lift':       round(float(row['lift']),        4),
    } for _, row in top.iterrows()]
