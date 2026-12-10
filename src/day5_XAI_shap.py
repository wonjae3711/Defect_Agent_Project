import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt #시각화 라이브러리
import shap #머신모델의 예측결과를 기반으로 센서별 기여도를 분석 XAI
from sklearn.feature_selection import VarianceThreshold #분산 0인 상수센서 제거
from sklearn.model_selection import train_test_split # 테스트, 시험
from imblearn.over_sampling import SMOTE # 불균형 해소를 위한 오버샘플링 모듈
import xgboost as xgb # 트리 알고리즘

plt.rcParams['font.family'] = 'Malgun Gothic' # 한글 폰트 설정
plt.rcParams['axes.unicode_minus'] = False # 음수 깨짐 방지

# 경로 설정
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "integrated_fab_data.csv")
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True) #깃허브용 file notfound 방지

df = pd.read_csv(data_path)
df['is_defect'] = (df['Pass/Fail'] == 1).astype(int)

# 데이터 전처리 및 XGBoost 모델 학습 (Day 3과 동일)
drop_cols = ['Wafer_ID', 'Lot_ID', 'Chamber_ID', 'Timestamp', 'Pass/Fail', 'is_defect']
feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]

X_raw = df[feature_cols].fillna(df[feature_cols].median())
y = df['is_defect']

vt = VarianceThreshold(threshold=0.0)
X_vt = vt.fit_transform(X_raw)
selected_features = list(np.array(feature_cols)[vt.get_support()])
X_df = pd.DataFrame(X_vt, columns=selected_features)

X_train, X_test, y_train, y_test = train_test_split(
X_df, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

model = xgb.XGBClassifier(
n_estimators=100,
max_depth=4,
learning_rate=0.1,
random_state=42,
eval_metric='logloss'
)
model.fit(X_train_res, y_train_res)

# SHAP TreeExplainer 계산 (전체 데이터 기준 물리적 해석)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_df)

# 평균 절대 SHAP 값 기준 Top 5 핵심 센서 추출
mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=selected_features).sort_values(ascending=False)
print("SHAP 평균 절대 기여도 Top 5")
print(mean_abs_shap.head(5))

# EdgeRing_RF_Hours와 가장 강하게 상호작용하는 2차 물리 센서 자동 탐색
rf_idx = selected_features.index('EdgeRing_RF_Hours')
interaction_idx = shap.approximate_interactions(rf_idx, shap_values, X_df)[0]
secondary_sensor = selected_features[interaction_idx]
print(f"\n'EdgeRing_RF_Hours'와 최대 상호작용을 일으키는 2차 물리 센서: [{secondary_sensor}]")

# Etch_Ch02 vs Etch_Ch03 (400h 초과 구간) 물리 센서 정밀 비교
high_rf_df = df[df['EdgeRing_RF_Hours'] > 400].copy()
ch_compare = high_rf_df[high_rf_df['Chamber_ID'].isin(['Etch_Ch02', 'Etch_Ch03'])].groupby('Chamber_ID')[
    ['is_defect', 'EdgeRing_RF_Hours', secondary_sensor] # 400시간 이상 데이터가 챔버2또는 3에 있는지 체크 후 그룹화
].agg({'is_defect': ['count', 'mean'], 'EdgeRing_RF_Hours': 'mean', secondary_sensor: ['mean', 'std']})

print("\n[400h 초과 구간] 정상 챔버(Etch_Ch02) vs 혐의 챔버(Etch_Ch03) 물리 센서 비교")
print(ch_compare)

# XAI 분석 시각화 (SHAP Dependence & 챔버별 물리 분포)
fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
fig.suptitle(f'Day 5 XAI 분석: EdgeRing_RF_Hours 400h 임계점 및 2차 물리 센서({secondary_sensor}) 상호작용',
fontsize=14, fontweight='bold', y=0.98)

# 좌측 패널: SHAP Dependence Plot (400시간 임계 커브 + 2차 센서 컬러링)
ax1 = axes[0]
sc = ax1.scatter(
X_df['EdgeRing_RF_Hours'],
shap_values[:, rf_idx],
c=X_df[secondary_sensor],
cmap='coolwarm',
alpha=0.75,
edgecolors='k',
linewidth=0.4,
s=38
)
cbar = plt.colorbar(sc, ax=ax1)
cbar.set_label(secondary_sensor, fontsize=10, fontweight='bold')

ax1.axvline(x=400, color='#D9534F', linestyle='--', linewidth=2.0, label='400h Hard Interlock 기준')
ax1.axhline(y=0, color='gray', linestyle=':', linewidth=1.2)
ax1.set_title('SHAP Dependence Plot (400h 비선형 불량 기여도 급등)', fontsize=12, fontweight='bold')
ax1.set_xlabel('EdgeRing_RF_Hours (누적 가동 시간)', fontsize=11)
ax1.set_ylabel('SHAP Value (불량 예측 기여도)', fontsize=11)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper left', fontsize=9.5)

# 우측 패널: 400h 초과 구간에서 Ch02 vs Ch03의 2차 물리 센서 분포 비교
ax2 = axes[1]
ch02_vals = high_rf_df[high_rf_df['Chamber_ID'] == 'Etch_Ch02'][secondary_sensor].dropna()
ch03_vals = high_rf_df[high_rf_df['Chamber_ID'] == 'Etch_Ch03'][secondary_sensor].dropna()

bp = ax2.boxplot(
[ch02_vals, ch03_vals],
tick_labels=['Etch_Ch02\n(정상 유지 챔버)', 'Etch_Ch03\n(불량 폭발 챔버)'],
patch_artist=True,
widths=0.45
)
colors = ['#5B9BD5', '#D9534F']
for patch, color in zip(bp['boxes'], colors):
patch.set_facecolor(color)
patch.set_alpha(0.75)

ax2.set_title(f'400h 초과 구간 챔버별 [{secondary_sensor}] 분포 비교', fontsize=12, fontweight='bold')
ax2.set_ylabel(secondary_sensor, fontsize=11)
ax2.grid(axis='y', linestyle=':', alpha=0.6)

plt.tight_layout(rect=[0, 0.02, 1, 0.93])
out_path = os.path.join(results_dir, "day5_shap_interaction.png")
plt.savefig(out_path, dpi=300)
plt.close()
