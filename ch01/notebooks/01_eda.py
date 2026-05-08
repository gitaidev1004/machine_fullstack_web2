import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. 데이터 로드 ──────────────────────────────────────
# CSV 로드
df = pd.read_csv('data/raw/sample.csv', encoding='utf-8')

# Excel 로드 (필요 시 주석 해제)
# df = pd.read_excel('data/raw/sample.xlsx', sheet_name='Sheet1')

print(f'데이터 크기: {df.shape}')        # (행 수, 열 수)
print(f'컬럼 목록: {df.columns.tolist()}')

# ── 2. 데이터 구조 확인 ─────────────────────────────────
# 처음 5행 확인
print(df.head())

# 데이터 타입 및 비결측 개수
print(df.info())

# 수치형 통계 요약
print(df.describe().round(2))

# 결측치 확인
print('\n결측치 현황:')
print(df.isnull().sum())
print(f'결측치 비율: {df.isnull().mean().round(3)}')

# ── 3. 데이터 분포 시각화 ───────────────────────────────
# 수치형 변수 히스토그램
df.hist(bins=30, figsize=(12, 8))
plt.suptitle('변수별 분포', fontsize=14)
plt.tight_layout()
plt.savefig('notebooks/hist.png', dpi=150)
plt.show()

# 상관관계 히트맵
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f',
            cmap='RdBu_r', center=0)
plt.title('특성 간 상관관계')
plt.tight_layout()
plt.savefig('notebooks/corr_heatmap.png', dpi=150)
plt.show()

# ── 4. 변수 간 관계 분석 ────────────────────────────────
# 주요 변수 간 산점도 행렬 (컬럼명을 실제 데이터에 맞게 수정하세요)
key_cols = ['feature1', 'feature2', 'feature3', 'target']
available = [c for c in key_cols if c in df.columns]
if len(available) >= 2:
    sns.pairplot(df[available], diag_kind='kde', corner=True)
    plt.savefig('notebooks/pairplot.png', dpi=120)
    plt.show()
