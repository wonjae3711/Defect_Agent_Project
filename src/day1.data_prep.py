import os
import sys
import pickle
import numpy as np
import pandas as pd
import pandas.core.indexes
from sklearn.impute import KNNImputer

# 구버전 pandas 피클 파일(LSWMD.pkl) 호환용
sys.modules['pandas.indexes'] = pandas.core.indexes

# 경로 설정
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
secom_path = os.path.join(data_dir, "uci-secom.csv")
wm_path = os.path.join(data_dir, "LSWMD.pkl")

# 1. SECOM 센서 데이터 로드 및 전처리
df_secom = pd.read_csv(secom_path)
print("SECOM 원본:", df_secom.shape)
print("Pass(-1) / Fail(1):", (df_secom['Pass/Fail'] == -1).sum(), "/", (df_secom['Pass/Fail'] == 1).sum())

# 결측치 40% 초과 센서 제거 후 KNNImputer(k=5)로 결측치 대치
null_ratio = df_secom.isnull().mean()
drop_cols = null_ratio[null_ratio > 0.4].index
df_clean = df_secom.drop(columns=drop_cols).copy()

num_cols = df_clean.select_dtypes(include=[np.number]).columns.drop('Pass/Fail')
imputer = KNNImputer(n_neighbors=5)
df_clean[num_cols] = imputer.fit_transform(df_clean[num_cols])
print("정제 후 SECOM:", df_clean.shape)

# KNN Imputer(K-Nearest Neighbors Imputer, K-최근접 이웃 결측치 대치 알고리즘) 적용
num_cols = df_clean.select_dtypes(include=[np.number]).columns.drop('Pass/Fail')
imputer = KNNImputer(n_neighbors=5)
df_clean[num_cols] = imputer.fit_transform(df_clean[num_cols])
print("정제 후 SECOM:", df_clean.shape)


# 2. WM-811K 웨이퍼 맵 로드 및 불량 라벨 정리
with open(wm_path, "rb") as f:
    df_wm = pickle.load(f, encoding="latin1")
print("WM-811K 전체:", len(df_wm))

def get_label(val):
    if isinstance(val, (list, np.ndarray)) and len(val) > 0 and len(val[0]) > 0:
        return str(val[0][0])
    return "unlabeled"

df_wm['failure_label'] = df_wm['failureType'].apply(get_label)
print(df_wm['failure_label'].value_counts())


# 3. 공정 센서 + 웨이퍼 맵 + 설비/소모품 이력 병합
pattern_pool = df_wm[~df_wm['failure_label'].isin(['none', 'unlabeled'])].reset_index(drop=True)
none_pool = df_wm[df_wm['failure_label'] == 'none'].sample(n=3000, random_state=42).reset_index(drop=True)

np.random.seed(42)
n = len(df_clean)

# 메타데이터 생성 (한 번에 붙여서 DataFrame 파편화 경고 방지)
meta_df = pd.DataFrame({
    'Wafer_ID': [f"W{i+1:04d}" for i in range(n)],
    'Lot_ID': [f"LOT_{(i // 25) + 1:03d}" for i in range(n)],
    'Slot_No': [(i % 25) + 1 for i in range(n)],
    'Product': np.random.choice(['Prod_A_2nm', 'Prod_B_4nm'], size=n, p=[0.6, 0.4]),
    'Chamber_ID': np.random.choice(['Etch_Ch01', 'Etch_Ch02', 'Etch_Ch03', 'Etch_Ch04'], size=n),
    'EdgeRing_RF_Hours': np.random.uniform(100, 420, size=n),
    'Last_PM_Days': np.random.randint(1, 25, size=n),
    'Split_Group': 'Mass_Prod'
}, index=df_clean.index)

df_clean = pd.concat([df_clean, meta_df], axis=1)

# 이상 시나리오 주입: 1100~1450번 구간 Etch_Ch03의 Edge Ring 수명(450h) 초과 -> Sensor 59 드리프트 & Edge-Ring 불량
cond_anomaly = (df_clean.index >= 1100) & (df_clean.index < 1450) & (df_clean['Chamber_ID'] == 'Etch_Ch03')
df_clean.loc[cond_anomaly, 'EdgeRing_RF_Hours'] = np.random.uniform(455, 520, size=cond_anomaly.sum())
df_clean.loc[cond_anomaly, 'Pass/Fail'] = 1
if '59' in df_clean.columns:
    df_clean.loc[cond_anomaly, '59'] += np.random.normal(4.5, 0.8, size=cond_anomaly.sum())

# 검증용 Split Lot 데이터 구성: 1450번 이후 Ch03 물량을 기존 부품(A) vs 신규 교체(B)로 분할
cond_split = (df_clean.index >= 1450) & (df_clean['Chamber_ID'] == 'Etch_Ch03')
split_idx = df_clean[cond_split].index
half = len(split_idx) // 2

idx_old = split_idx[:half]
idx_new = split_idx[half:]

df_clean.loc[idx_old, 'Split_Group'] = 'Split_A_Old_EdgeRing'
df_clean.loc[idx_old, 'EdgeRing_RF_Hours'] = np.random.uniform(470, 530, size=len(idx_old))
df_clean.loc[idx_old, 'Pass/Fail'] = 1
if '59' in df_clean.columns:
    df_clean.loc[idx_old, '59'] += np.random.normal(4.8, 0.7, size=len(idx_old))

df_clean.loc[idx_new, 'Split_Group'] = 'Split_B_New_EdgeRing'
df_clean.loc[idx_new, 'EdgeRing_RF_Hours'] = np.random.uniform(5, 30, size=len(idx_new))
df_clean.loc[idx_new, 'Pass/Fail'] = -1

# 웨이퍼 맵 실제 패턴 매핑
er_maps = pattern_pool[pattern_pool['failure_label'] == 'Edge-Ring'].reset_index(drop=True)
etc_maps = pattern_pool[pattern_pool['failure_label'] != 'Edge-Ring'].reset_index(drop=True)

labels = []
die_sizes = []

for i, row in df_clean.iterrows():
    if row['Pass/Fail'] == -1:
        sample = none_pool.iloc[i % len(none_pool)]
        labels.append('none')
        die_sizes.append(int(sample['dieSize']))
    elif row['Chamber_ID'] == 'Etch_Ch03' and row['EdgeRing_RF_Hours'] > 450:
        sample = er_maps.iloc[i % len(er_maps)]
        labels.append('Edge-Ring')
        die_sizes.append(int(sample['dieSize']))
    else:
        sample = etc_maps.iloc[i % len(etc_maps)]
        labels.append(sample['failure_label'])
        die_sizes.append(int(sample['dieSize']))

df_clean['WaferMap_Pattern'] = labels
df_clean['Die_Size'] = die_sizes

# 4. 최종 결과 저장
df_clean.to_csv(os.path.join(data_dir, "integrated_fab_data.csv"), index=False)

wm_subset = pd.concat([
    pattern_pool[['waferMap', 'dieSize', 'failure_label']],
    df_wm[df_wm['failure_label'] == 'none'].sample(n=5000, random_state=42)[['waferMap', 'dieSize', 'failure_label']]
], ignore_index=True)
wm_subset.to_pickle(os.path.join(data_dir, "wm811k_labeled_subset.pkl"))

print("저장 완료:", df_clean.shape)
print(df_clean['WaferMap_Pattern'].value_counts())
