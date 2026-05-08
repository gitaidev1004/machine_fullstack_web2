# ============================================================
# User-Based CF 동작 원리 시뮬레이션
# ============================================================
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr

print("=" * 55)
print("User-Based CF 동작 원리 시뮬레이션")
print("=" * 55)

# 사용자-영화 평점 행렬 (0=미평가)
# 영화:   인셉션  인터스텔라  기생충  아바타  타이타닉
ratings = {
    '사용자A': [5,    5,      4,      3,      2],   # 공상과학 선호
    '사용자B': [4,    5,      3,      4,      2],   # 공상과학 선호 (A와 유사)
    '사용자C': [2,    1,      5,      2,      5],   # 드라마 선호
    '대상':    [5,    5,      0,      0,      1],   # 기생충/아바타 미평가
}
movies = ['인셉션','인터스텔라','기생충','아바타','타이타닉']

print("\n사용자-영화 평점 행렬:")
print(f"{'':10s}", end="")
for m in movies: print(f"{m:>10}", end="")
print()
for user, r in ratings.items():
    print(f"{user:10s}", end="")
    for v in r: print(f"{v:>10}", end="")
    print()

# Step 1: 코사인 유사도 계산
target   = np.array(ratings['대상'])
others   = {u: np.array(v) for u, v in ratings.items() if u != '대상'}

print("\n[Step 1] 대상 사용자 vs 다른 사용자 유사도:")
sims = {}
for user, vec in others.items():
    # 공통 평가 항목만 사용
    mask = (target > 0) & (vec > 0)
    if mask.sum() >= 2:
        cos = cosine_similarity(target[mask].reshape(1,-1), vec[mask].reshape(1,-1))[0][0]
        prs, _ = pearsonr(target[mask], vec[mask])
    else:
        cos = prs = 0.0
    sims[user] = {'cosine': cos, 'pearson': prs}
    print(f"  {user}: 코사인={cos:.4f}  피어슨={prs:.4f}")

# Step 2: 미평가 아이템 예측
print("\n[Step 2] 가중 평균으로 미평가 영화 예측:")
for i, movie in enumerate(movies):
    if target[i] == 0:
        numer, denom = 0.0, 0.0
        for user, vec in others.items():
            if vec[i] > 0:
                w = sims[user]['pearson']
                numer += w * vec[i]
                denom += abs(w)
        pred = numer / denom if denom > 0 else 0
        print(f"  {movie}: 예측 평점 = {pred:.3f}")

# 코사인 vs 피어슨 비교 (편향 예시)
print("\n" + "=" * 55)
print("코사인 유사도 vs 피어슨 상관계수 — 편향 비교")
print("=" * 55)
A = np.array([5, 5, 3, 3])  # 높게 주는 스타일
B = np.array([3, 3, 1, 1])  # 낮게 주는 스타일 (취향=A와 동일)
C = np.array([3, 3, 5, 5])  # 취향 반대

cos_AB = cosine_similarity(A.reshape(1,-1), B.reshape(1,-1))[0][0]
cos_AC = cosine_similarity(A.reshape(1,-1), C.reshape(1,-1))[0][0]
prs_AB, _ = pearsonr(A, B)
prs_AC, _ = pearsonr(A, C)

print(f"\nA vs B (취향 같음):")
print(f"  코사인={cos_AB:.4f}  피어슨={prs_AB:.4f}")
print(f"A vs C (취향 반대):")
print(f"  코사인={cos_AC:.4f}  피어슨={prs_AC:.4f}")
print("→ 피어슨이 편향을 제거하여 취향을 더 정확히 측정")
