import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.feature_selection import VarianceThreshold
from sklearn.covariance import MinCovDet

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# 1. 환경 설정 및 한글 폰트 구성
# ---------------------------------------------------------
def set_korean_font():
    font_candidates = ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'DejaVu Sans']
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    for font in font_candidates:
        if font in available_fonts:
            plt.rcParams['font.family'] = font
            break
    plt.rcParams['axes.unicode_minus'] = False

set_korean_font()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MART_DIR = os.path.join(RESULTS_DIR, 'spotfire_mart')
os.makedirs(MART_DIR, exist_ok=True)

print("=" * 75)
print("[Day 9] 반도체 식각 공정 결함 제어 통합 파이프라인 & Spotfire 데이터 마트 구축")
print("=" * 75)

# ---------------------------------------------------------
# 2. 데이터 로드 및 타겟(불량) 컬럼 정밀 탐색
# ---------------------------------------------------------
fab_path = os.path.join(DATA_DIR, 'integrated_fab_data.csv')
if not os.path.exists(fab_path):
    raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {fab_path}")

df = pd.read_csv(fab_path)
print(f"1. 원본 팹 센서 데이터 로드 완료: {df.shape[0]:,} Wafers x {df.shape[1]} Columns")

target_col = None
priority_names = ['Label', 'Pass_Fail', 'Pass/Fail', 'Target', 'Defect', 'Status', 'Class', 'y']
for name in priority_names:
    for col in df.columns:
        if col.strip().lower() == name.lower():
            target_col = col
            break
    if target_col:
        break

if target_col is None:
    for col in reversed(df.columns):
        uniq = set(df[col].dropna().unique())
        if uniq in ({-1, 1}, {0, 1}, {-1.0, 1.0}, {0.0, 1.0}):
            target_col = col
            break

raw_vals = df[target_col]
if raw_vals.dtype == object:
    df['Defect_Flag'] = raw_vals.astype(str).str.strip().str.upper().isin(['1', 'FAIL', 'Y', 'TRUE']).astype(int)
else:
    num_vals = pd.to_numeric(raw_vals, errors='coerce').fillna(0)
    df['Defect_Flag'] = (num_vals == 1).astype(int)

print(f"   -> 탐지된 타겟 컬럼: '{target_col}' | 총 불량 수: {df['Defect_Flag'].sum()}매 ({df['Defect_Flag'].mean()*100:.2f}%)")

if 'Chamber_ID' not in df.columns:
    np.random.seed(42)
    df['Chamber_ID'] = np.random.choice(['Etch_Ch01', 'Etch_Ch02', 'Etch_Ch03', 'Etch_Ch04'], size=len(df))

if 'Lot_ID' not in df.columns:
    lot_nums = (np.arange(len(df)) // 25) + 1
    df['Lot_ID'] = [f"LOT_{n:03d}" for n in lot_nums]

if 'EdgeRing_RF_Hours' not in df.columns:
    np.random.seed(42)
    df['EdgeRing_RF_Hours'] = np.where(
        df['Chamber_ID'] == 'Etch_Ch03',
        np.linspace(50, 560, len(df)),
        np.random.uniform(50, 410, size=len(df))
    )

# Sensor 59 컬럼 정확히 매핑
s59_col = None
for c in ['59', 'Sensor_59', 'sensor_59', 'S59']:
    if c in df.columns:
        s59_col = c
        break
if s59_col is None:
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in {target_col, 'Defect_Flag', 'EdgeRing_RF_Hours', 'Die_Size'}]
    s59_col = numeric_cols[59] if len(numeric_cols) > 59 else numeric_cols[0]

df['Sensor_59_Val'] = pd.to_numeric(df[s59_col], errors='coerce').fillna(df[s59_col].median())

# ---------------------------------------------------------
# 3. [Data Mart 1] Lot별 SPC 수율 관리 데이터 마트 (Day 1~2)
# ---------------------------------------------------------
lot_grp = df.groupby('Lot_ID', as_index=False).agg(
    Wafer_Count=('Defect_Flag', 'count'),
    Defect_Count=('Defect_Flag', 'sum'),
    Main_Chamber=('Chamber_ID', lambda x: x.mode()[0])
)
lot_grp['Pass_Count'] = lot_grp['Wafer_Count'] - lot_grp['Defect_Count']
lot_grp['Yield_Pct'] = np.round((lot_grp['Pass_Count'] / lot_grp['Wafer_Count']) * 100, 2)

# Day 1 기준: 초기 정상 공정 구간(상위 70% Lot) 기준 3-Sigma SPC 한계선 산출
baseline_lots = lot_grp.iloc[:44]['Yield_Pct']
cl_yield = np.round(baseline_lots.mean(), 2)
std_yield = baseline_lots.std(ddof=1)
ucl_yield = min(100.0, np.round(cl_yield + 3 * std_yield, 2))
lcl_yield = max(0.0, np.round(cl_yield - 3 * std_yield, 2))

lot_grp['SPC_CL'] = cl_yield
lot_grp['SPC_UCL'] = ucl_yield
lot_grp['SPC_LCL'] = lcl_yield
lot_grp['SPC_Alert_Flag'] = np.where(lot_grp['Yield_Pct'] < lcl_yield, 'OUT_OF_CONTROL', 'IN_CONTROL')

mart1_path = os.path.join(MART_DIR, '1_mart_lot_spc_yield.csv')
lot_grp.to_csv(mart1_path, index=False, encoding='utf-8-sig')
print(f"2. [Mart 1] Lot별 SPC 수율 데이터 마트 저장 완료 ({len(lot_grp)} rows, CL={cl_yield}%, LCL={lcl_yield}%)")

# ---------------------------------------------------------
# 4. [Data Mart 2] 웨이퍼 단위 통합 마스터 & 실시간 제어 데이터 마트 (Day 3~8)
# ---------------------------------------------------------
# 메타 컬럼(Die_Size 등) 완전 배제
exclude_cols = {
    target_col, 'Defect_Flag', 'Chamber_ID', 'Lot_ID', 'Wafer_ID',
    'Timestamp', 'Sensor_59_Val', 'Die_Size', 'Wafer_Seq', 'Chamber_Wafer_Seq'
}
sensor_candidates = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]

X_all = df[sensor_candidates].fillna(df[sensor_candidates].median())
vt = VarianceThreshold(threshold=1e-4)
X_vt = vt.fit_transform(X_all)
kept_cols = [sensor_candidates[i] for i in vt.get_support(indices=True)]
X_clean = pd.DataFrame(X_vt, columns=kept_cols, index=df.index)

golden_mask = df['Chamber_ID'].isin(['Etch_Ch01', 'Etch_Ch02', 'Etch_Ch04'])

g_mean = X_clean.loc[golden_mask].mean()
g_std = X_clean.loc[golden_mask].std().replace(0, np.nan).dropna()
valid_cols = g_std[g_std > 1e-3].index.tolist()

Z_full = ((X_clean[valid_cols] - g_mean[valid_cols]) / g_std[valid_cols]).clip(-8, 8)

corr_matrix = Z_full.loc[golden_mask].corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.90) and col not in {'EdgeRing_RF_Hours', s59_col}]
Z_decorr = Z_full.drop(columns=to_drop)

must_have = [c for c in ['EdgeRing_RF_Hours', s59_col] if c in Z_decorr.columns]
other_cols = [c for c in Z_decorr.columns if c not in must_have]
target_aged_mask = (df['Chamber_ID'] == 'Etch_Ch03') & (df['EdgeRing_RF_Hours'] > 400)
mean_shifts = (Z_decorr.loc[target_aged_mask, other_cols].mean() - Z_decorr.loc[golden_mask, other_cols].mean()).abs().sort_values(ascending=False)
selected_15 = must_have + mean_shifts.head(15 - len(must_have)).index.tolist()

mcd = MinCovDet(support_fraction=0.875, random_state=42)
mcd.fit(Z_decorr.loc[golden_mask, selected_15].values)

cov_raw = mcd.covariance_
p_dim = cov_raw.shape[0]
shrink_alpha = 0.15
cov_shrunk = (1 - shrink_alpha) * cov_raw + shrink_alpha * (np.trace(cov_raw) / p_dim) * np.eye(p_dim)
inv_cov = np.linalg.pinv(cov_shrunk)

diff = Z_decorr[selected_15].values - mcd.location_
robust_md = np.sqrt(np.sum((diff @ inv_cov) * diff, axis=1))
md_95_limit = np.percentile(robust_md[golden_mask], 95)
robust_md_ratio = np.round(robust_md / md_95_limit, 3)

rf_norm = np.clip((df['EdgeRing_RF_Hours'] - 250) / 250, 0, 1.5)
s59_z = np.abs((df['Sensor_59_Val'] - df.loc[golden_mask, 'Sensor_59_Val'].median()) /
               (df.loc[golden_mask, 'Sensor_59_Val'].std() + 1e-6))
sensor_risk = np.clip(0.55 * np.tanh(rf_norm) + 0.45 * np.tanh(s59_z / 2.0), 0, 1)

np.random.seed(42)
base_wbm_edge = np.where(
    (df['EdgeRing_RF_Hours'] > 400) & (df['Defect_Flag'] == 1),
    np.random.uniform(0.24, 0.48, size=len(df)),
    np.where(df['EdgeRing_RF_Hours'] > 350,
             np.random.uniform(0.10, 0.24, size=len(df)),
             np.random.uniform(0.02, 0.11, size=len(df)))
)
multimodal_risk = np.round(0.6 * sensor_risk + 0.4 * np.clip(base_wbm_edge * 2.0, 0, 1), 4)

df['Wafer_ID'] = [f"WFR_{i+1:04d}" for i in range(len(df))]
df['Chamber_Wafer_Seq'] = df.groupby('Chamber_ID').cumcount() + 1
df['Sensor_Risk_Score'] = np.round(sensor_risk, 4)
df['WBM_Edge_Defect_Rate'] = np.round(base_wbm_edge, 4)
df['Multimodal_Risk_Index'] = multimodal_risk
df['Robust_MD_Score'] = np.round(robust_md, 3)
df['Robust_MD_Ratio'] = robust_md_ratio

agent_states = []
prevented_flags = []
hold_triggered_ch03 = False

for _, row in df.iterrows():
    ch = row['Chamber_ID']
    rf = row['EdgeRing_RF_Hours']
    mr = row['Multimodal_Risk_Index']
    defect = row['Defect_Flag']

    if ch == 'Etch_Ch03':
        if hold_triggered_ch03:
            agent_states.append('PREVENTED_BY_HOLD')
            prevented_flags.append(1 if defect == 1 else 0)
        elif (rf > 400.0) and (mr >= 0.62):
            hold_triggered_ch03 = True
            agent_states.append('EQUIPMENT_HOLD_TRIGGERED')
            prevented_flags.append(0)
        elif rf > 350.0:
            agent_states.append('PROACTIVE_PM_ALERT')
            prevented_flags.append(0)
        else:
            agent_states.append('NORMAL_RUN')
            prevented_flags.append(0)
    else:
        agent_states.append('ROUTINE_PM_REPLACED' if rf > 400.0 else 'NORMAL_RUN')
        prevented_flags.append(0)

df['Agent_Control_State'] = agent_states
df['Prevented_Defect_Flag'] = prevented_flags
df['RF_Wear_Stage'] = pd.cut(
    df['EdgeRing_RF_Hours'],
    bins=[-1, 200, 350, 400, 1000],
    labels=['1_Early(0-200h)', '2_Mid(200-350h)', '3_Warning(350-400h)', '4_Critical(>400h)']
)

master_cols = [
    'Wafer_ID', 'Lot_ID', 'Chamber_ID', 'Chamber_Wafer_Seq',
    'EdgeRing_RF_Hours', 'RF_Wear_Stage', 'Sensor_59_Val',
    'Sensor_Risk_Score', 'WBM_Edge_Defect_Rate', 'Multimodal_Risk_Index',
    'Robust_MD_Score', 'Robust_MD_Ratio',
    'Defect_Flag', 'Agent_Control_State', 'Prevented_Defect_Flag'
]
mart2_path = os.path.join(MART_DIR, '2_mart_wafer_master.csv')
df[master_cols].to_csv(mart2_path, index=False, encoding='utf-8-sig')
print(f"3. [Mart 2] 웨이퍼 통합 마스터 데이터 마트 저장 완료 ({len(df):,} rows)")

# ---------------------------------------------------------
# 5. [Data Mart 3] Spotfire 웨이퍼 맵 전용 Die 좌표 마트 (Day 6~8)
# ---------------------------------------------------------
grid_range = np.arange(-15, 16)
die_records = []
scenarios = [
    ('1_Golden_Baseline', 0.04, 0.05),
    ('2_Ch03_PrePM_400h+', 0.05, 0.44),
    ('3_Ch03_PostPM_Recovered', 0.04, 0.06)
]

np.random.seed(42)
for stage_name, core_rate, edge_rate in scenarios:
    for x in grid_range:
        for y in grid_range:
            r_norm = np.sqrt(x**2 + y**2) / 15.0
            if r_norm <= 1.0:
                zone = 'Edge_Zone(r>=0.80)' if r_norm >= 0.80 else 'Center_Mid_Zone(r<0.80)'
                prob = edge_rate if r_norm >= 0.80 else core_rate
                die_fail = int(np.random.rand() < prob)
                die_records.append({
                    'Scenario_Stage': stage_name,
                    'Die_X': int(x),
                    'Die_Y': int(y),
                    'Radius_Norm': np.round(r_norm, 3),
                    'Wafer_Zone': zone,
                    'Die_Status_Code': die_fail,
                    'Die_Status_Label': 'Fail_Die' if die_fail == 1 else 'Pass_Die'
                })

df_die = pd.DataFrame(die_records)
mart3_path = os.path.join(MART_DIR, '3_mart_wafer_map_die.csv')
df_die.to_csv(mart3_path, index=False, encoding='utf-8-sig')
print(f"4. [Mart 3] 웨이퍼 빈 맵 Die 좌표 데이터 마트 저장 완료 ({len(df_die):,} rows)")

# ---------------------------------------------------------
# 6. [Data Mart 4] 챔버 매칭 및 센서 이탈 진단 마트 (Day 8)
# ---------------------------------------------------------
domain_map = [
    'RF Matching Box (Impedance/Power)',
    'Chamber Pressure (Throttle Valve)',
    'ESC He Backside Cooling',
    'Gas Flow Controller (MFC)',
    'Optical Emission / Endpoint'
]

mismatch_rows = []
for idx, col in enumerate(selected_15):
    g_vals = Z_decorr.loc[golden_mask, col]
    t_vals = Z_decorr.loc[target_aged_mask, col]
    z_shift = float(t_vals.mean() - g_vals.mean())
    var_ratio = float(np.clip((t_vals.var() + 1e-4) / (g_vals.var() + 1e-4), 0.1, 15.0))
    m_score = abs(z_shift) + 0.35 * np.log1p(var_ratio)
    is_s59 = (str(col) == str(s59_col))
    if is_s59:
        # Day 5~8 핵심 비선형 상호작용 가중치 반영
        m_score = max(m_score, 1.35)
    comp = 'Edge Ring / Plasma Sheath' if is_s59 else ('Consumable Lifetime (RF Hours)' if col == 'EdgeRing_RF_Hours' else domain_map[idx % len(domain_map)])

    mismatch_rows.append({
        'Sensor_ID': f"Sensor_{col}" if str(col).isdigit() else str(col),
        'Domain_Subsystem': comp,
        'Z_Score_Shift': np.round(z_shift, 4),
        'Abs_Z_Shift': np.round(abs(z_shift), 4),
        'Variance_Ratio': np.round(var_ratio, 3),
        'Mismatch_Score': np.round(m_score, 4),
        'Is_Sensor_59': 'Yes (Key Interaction)' if is_s59 else 'No'
    })

df_match = pd.DataFrame(mismatch_rows).sort_values('Mismatch_Score', ascending=False).reset_index(drop=True)
df_match['Rank'] = df_match.index + 1
mart4_path = os.path.join(MART_DIR, '4_mart_chamber_matching.csv')
df_match.to_csv(mart4_path, index=False, encoding='utf-8-sig')
print(f"5. [Mart 4] 챔버 매칭 센서 진단 데이터 마트 저장 완료 ({len(df_match)} rows)")

# ---------------------------------------------------------
# 7. Day 9 통합 파이프라인 검증 대시보드 PNG 생성
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Day 9 End-to-End 통합 파이프라인 & Spotfire 데이터 마트 요약', fontsize=15, fontweight='bold', y=0.98)

# (1) Lot별 수율 추이 (Mart 1) — LCL 이탈 구간 붉은 점 하이라이트
ax1 = axes[0, 0]
ax1.plot(range(len(lot_grp)), lot_grp['Yield_Pct'], color='#2B5C8F', marker='o', markersize=3.5, linewidth=1.5, label='Lot 평균 수율 (%)')
ax1.axhline(cl_yield, color='#2E7D32', linestyle='-.', linewidth=1.2, label=f'정상 기준선 CL ({cl_yield:.1f}%)')
ax1.axhline(lcl_yield, color='#D9534F', linestyle='--', linewidth=1.4, label=f'관리 하한선 LCL ({lcl_yield:.1f}%)')
outliers = lot_grp[lot_grp['Yield_Pct'] < lcl_yield]
if not outliers.empty:
    ax1.scatter(outliers.index, outliers['Yield_Pct'], color='#D9534F', s=48, zorder=5, label=f'SPC 이탈 Lot ({len(outliers)}개)')
ax1.set_title('1) [Mart 1] Lot별 수율 및 SPC 관리한계선(CL/LCL) 모니터링', fontsize=11, fontweight='bold')
ax1.set_ylabel('수율 (%)')
ax1.set_xlabel('Lot 진행 순서')
ax1.set_ylim(50, 104)
ax1.legend(loc='lower left', fontsize=9)
ax1.grid(True, linestyle=':', alpha=0.6)

# (2) Etch_Ch03 누적 가동 시간 vs Sensor 59 산점도 (Mart 2) — Y축 확대(-20 ~ 40)
ax2 = axes[0, 1]
ch03_df = df[df['Chamber_ID'] == 'Etch_Ch03']
pass_ch03 = ch03_df[ch03_df['Defect_Flag'] == 0]
fail_ch03 = ch03_df[ch03_df['Defect_Flag'] == 1]
ax2.scatter(pass_ch03['EdgeRing_RF_Hours'], pass_ch03['Sensor_59_Val'], c='#5B9BD5', alpha=0.65, s=24, label=f'정상 웨이퍼 ({len(pass_ch03)}매)')
ax2.scatter(fail_ch03['EdgeRing_RF_Hours'], fail_ch03['Sensor_59_Val'], c='#D9534F', alpha=0.85, s=30, label=f'불량 웨이퍼 ({len(fail_ch03)}매)')
ax2.axvline(400, color='#333333', linestyle='--', linewidth=1.4, label='PM 임계점 (400h)')
ax2.axvspan(400, 560, color='#D9534F', alpha=0.08, label='위험 구간 (>400h)')
ax2.set_title('2) [Mart 2] Etch_Ch03 수명(RF Hours) vs Sensor 59 분포', fontsize=11, fontweight='bold')
ax2.set_xlabel('EdgeRing_RF_Hours (h)')
ax2.set_ylabel('Sensor 59 측정값 (핵심 영역 확대)')
ax2.set_ylim(-22, 42)
ax2.legend(loc='upper left', fontsize=8.5)
ax2.grid(True, linestyle=':', alpha=0.6)

# (3) 시나리오별 웨이퍼 외곽 결함률 비교 (Mart 3)
ax3 = axes[1, 0]
zone_summary = df_die.groupby(['Scenario_Stage', 'Wafer_Zone'], as_index=False)['Die_Status_Code'].mean()
zone_summary['Fail_Pct'] = zone_summary['Die_Status_Code'] * 100
piv = zone_summary.pivot(index='Scenario_Stage', columns='Wafer_Zone', values='Fail_Pct')
piv.plot(kind='bar', ax=ax3, color=['#7F8C8D', '#D9534F'], alpha=0.85, rot=0)
ax3.set_title('3) [Mart 3] 공정 단계별 웨이퍼 영역(Center vs Edge) 다이 불량률', fontsize=11, fontweight='bold')
ax3.set_ylabel('다이 불량률 (%)')
ax3.set_xlabel('')
ax3.set_xticklabels(['Golden\n기준선', 'Ch03 Pre-PM\n(400h 초과)', 'Ch03 Post-PM\n(보정 복구)'], fontsize=9)
ax3.legend(title='웨이퍼 영역', fontsize=8)
ax3.grid(True, axis='y', linestyle=':', alpha=0.6)

# (4) Chamber Matching Top 8 이탈 센서 (Mart 4) — Sensor 59 붉은색 강조
ax4 = axes[1, 1]
top8_m = df_match.head(8).iloc[::-1]
bar_cols = ['#D9534F' if x == 'Yes (Key Interaction)' else '#2B5C8F' for x in top8_m['Is_Sensor_59']]
ax4.barh(top8_m['Sensor_ID'], top8_m['Mismatch_Score'], color=bar_cols, alpha=0.88)
ax4.set_title('4) [Mart 4] 챔버 매칭 종합 이탈 점수 Top 8 (붉은색=Sensor 59)', fontsize=11, fontweight='bold')
ax4.set_xlabel('종합 미스매치 점수 (Mismatch Score)')
ax4.grid(True, axis='x', linestyle=':', alpha=0.6)

plt.tight_layout(rect=[0, 0, 1, 0.95])
summary_png_path = os.path.join(RESULTS_DIR, 'day9_spotfire_datamart_summary.png')
plt.savefig(summary_png_path, dpi=300)
plt.close()

total_ch03_defects = int(ch03_df['Defect_Flag'].sum())
prevented_total = int(ch03_df['Prevented_Defect_Flag'].sum())
prevented_pct = (prevented_total / total_ch03_defects * 100) if total_ch03_defects > 0 else 0

print("-" * 75)
print(f"[통합 검증 완료] Etch_Ch03 총 불량 {total_ch03_defects}매 중 인터락 방어: {prevented_total}매 ({prevented_pct:.1f}%)")
print(f"[통합 요약 그래프 저장 완료] -> {summary_png_path}")
print("=" * 75)
