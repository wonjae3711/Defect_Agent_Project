import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# 한글 폰트 깨짐 방지 설정 (Windows 기준 맑은 고딕)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 경로 설정 (Defect_Agent 최상위 폴더 기준)
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "integrated_fab_data.csv")
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)

df = pd.read_csv(data_path)
df['is_defect'] = (df['Pass/Fail'] == 1).astype(int)


# [데이터 집계] Day 1 ~ Day 4 핵심 지표 산출
# Day 1: Lot별 수율(%) 추이 및 3-Sigma LCL
lot_yield = df.groupby('Lot_ID')['is_defect'].apply(lambda x: (1 - x.mean()) * 100)
mean_yield = lot_yield.mean()
std_yield = lot_yield.std(ddof=1)
lcl_3sigma = mean_yield - 3 * std_yield

# Day 2: 챔버별 불량률(%)
chamber_defect = df.groupby('Chamber_ID')['is_defect'].mean() * 100

# Day 3: XGBoost Top 5 Feature Importance
drop_cols = ['Wafer_ID', 'Lot_ID', 'Chamber_ID', 'Timestamp', 'Pass/Fail', 'is_defect']
feature_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
X = df[feature_cols].fillna(df[feature_cols].median())
y = df['is_defect']

vt = VarianceThreshold(threshold=0.0)
X_vt = vt.fit_transform(X)
selected_features = np.array(feature_cols)[vt.get_support()]

X_train, X_test, y_train, y_test = train_test_split(X_vt, y, test_size=0.2, random_state=42, stratify=y)
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss')
model.fit(X_train_res, y_train_res)

importances = pd.Series(model.feature_importances_, index=selected_features).sort_values(ascending=True)
top5_features = importances.tail(5)

# Day 4: Etch_Ch03 EdgeRing_RF_Hours 구간별 불량률(%)
df_ch03 = df[df['Chamber_ID'] == 'Etch_Ch03'].copy()
bins = [0, 100, 200, 300, 400, 500, 600]
labels = ['0-100h', '100-200h', '200-300h', '300-400h', '400-500h', '500-600h']
df_ch03['RF_Bin'] = pd.cut(df_ch03['EdgeRing_RF_Hours'], bins=bins, labels=labels)
bin_defect = df_ch03.groupby('RF_Bin', observed=False)['is_defect'].mean() * 100


# [시각화] 2x2 포트폴리오 종합 리포트 대시보드 생성
fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=300)
fig.suptitle('반도체 식각(Etch) 공정 결함 격리 및 근본 원인 분석 종합 대시보드 (Day 1 ~ Day 4)',
             fontsize=17, fontweight='bold', y=0.97)

# Panel 1 (좌상): Day 1 SPC Lot별 수율 추이
ax1 = axes[0, 0]
x_idx = np.arange(len(lot_yield))
ax1.plot(x_idx, lot_yield.values, marker='o', markersize=4, color='#2B5C8F', linewidth=1.5, label='Lot Yield (%)')
ax1.axhline(mean_yield, color='#2E8B57', linestyle='--', linewidth=1.3, label=f'Mean ({mean_yield:.1f}%)')
ax1.axhline(lcl_3sigma, color='#D9534F', linestyle='--', linewidth=1.5, label=f'3-Sigma LCL ({lcl_3sigma:.1f}%)')

outliers = lot_yield[lot_yield < lcl_3sigma]
for lot_name, val in outliers.items():
    idx = list(lot_yield.index).index(lot_name)
    ax1.scatter(idx, val, color='#D9534F', s=80, zorder=5)
    ax1.annotate(f'{lot_name}\n({val:.1f}%)', (idx, val), textcoords="offset points",
                 xytext=(-15, 10), fontsize=9, fontweight='bold', color='#D9534F')

ax1.set_title('[Day 1] 이상 탐지: SPC Lot별 수율 관리도', fontsize=13, fontweight='bold', pad=10)
ax1.set_ylabel('Yield (%)', fontsize=11)
ax1.set_xlabel('Production Lot Sequence', fontsize=10)
ax1.set_ylim(65, 105)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='lower left', fontsize=9)

# Panel 2 (우상): Day 2 챔버별 불량률 비교 
ax2 = axes[0, 1]
colors_ch = ['#D9534F' if ch == 'Etch_Ch03' else '#8FAADC' for ch in chamber_defect.index]
bars2 = ax2.bar(chamber_defect.index, chamber_defect.values, color=colors_ch, width=0.55, edgecolor='black', linewidth=0.7)
for bar in bars2:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 1.0, f'{h:.2f}%', ha='center', va='bottom',
             fontsize=10, fontweight='bold', color='#D9534F' if h > 20 else '#333333')

ax2.set_title('[Day 2] 설비 격리: 챔버별 불량률 비교 (p = 7.33e-35)', fontsize=13, fontweight='bold', pad=10)
ax2.set_ylabel('Defect Rate (%)', fontsize=11)
ax2.set_ylim(0, 40)
ax2.grid(axis='y', linestyle=':', alpha=0.6)

# Panel 3 (좌하): Day 3 XGBoost Top 5 핵심 원인 인자
ax3 = axes[1, 0]
colors_feat = ['#D9534F' if feat == 'EdgeRing_RF_Hours' else '#5B9BD5' for feat in top5_features.index]
bars3 = ax3.barh(top5_features.index, top5_features.values, color=colors_feat, height=0.55, edgecolor='black', linewidth=0.7)
for bar in bars3:
    w = bar.get_width()
    ax3.text(w + 0.005, bar.get_y() + bar.get_height()/2, f'{w:.3f}', va='center', ha='left', fontsize=10, fontweight='bold')

ax3.set_title('[Day 3] 원인 규명: XGBoost 불량 예측 핵심 인자 Top 5 (F1 = 0.9048)', fontsize=13, fontweight='bold', pad=10)
ax3.set_xlabel('Feature Importance (Gain)', fontsize=11)
ax3.set_xlim(0, top5_features.max() * 1.18)
ax3.grid(axis='x', linestyle=':', alpha=0.6)

# Panel 4 (우하): Day 4 EdgeRing_RF_Hours 구간별 불량률 및 PM 기준선
ax4 = axes[1, 1]
colors_bin = ['#D9534F' if val > 50 else '#4CAF50' for val in bin_defect.values]
bars4 = ax4.bar(bin_defect.index, bin_defect.values, color=colors_bin, width=0.55, edgecolor='black', linewidth=0.7)
for bar in bars4:
    h = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2, h + 2.0, f'{h:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax4.axvline(x=3.5, color='#FF8C00', linestyle='--', linewidth=2.2, label='선제적 PM 교체 기준 (350h / 400h 임계점 직전)')
ax4.set_title('[Day 4] 조치 수립: Etch_Ch03 EdgeRing 가동시간별 불량률', fontsize=13, fontweight='bold', pad=10)
ax4.set_ylabel('Defect Rate (%)', fontsize=11)
ax4.set_xlabel('EdgeRing Cumulative RF Hours', fontsize=10)
ax4.set_ylim(0, 115)
ax4.grid(axis='y', linestyle=':', alpha=0.6)
ax4.legend(loc='upper left', fontsize=9.5)

plt.tight_layout(rect=[0, 0.02, 1, 0.94])
output_path = os.path.join(results_dir, "defect_agent_summary_dashboard.png")
plt.savefig(output_path, dpi=300)
plt.close()

print(f" 종합 대시보드 이미지 저장 완료: {output_path}")
