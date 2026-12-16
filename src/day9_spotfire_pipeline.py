import os
import sys
import pickle
import numpy as np
import pandas as pd
import pandas.core.indexes
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 1. 한글 폰트 및 환경 설정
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
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MART_DIR = os.path.join(RESULTS_DIR, "spotfire_mart")
os.makedirs(MART_DIR, exist_ok=True)

# 2. 데이터 로드 및 표준 컬럼 정리
fab_path = os.path.join(DATA_DIR, "integrated_fab_data.csv")
if not os.path.exists(fab_path):
    raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {fab_path}")

df = pd.read_csv(fab_path).copy()

# 불량 라벨 표준화
target_candidates = ['is_defect', 'Pass/Fail', 'Defect', 'defect', 'Label', 'label', 'target', 'Fail']
target_col = next((c for c in target_candidates if c in df.columns), None)
raw_target = df[target_col]
if pd.api.types.is_numeric_dtype(raw_target):
    df['is_defect'] = (raw_target == 1).astype(int)
else:
    df['is_defect'] = raw_target.astype(str).str.strip().str.lower().isin(
        ['1', 'fail', 'defect', 'true', 'yes']
    ).astype(int)

# Sensor 59 매핑 및 정상 챔버(Ch01, 02, 04) 기준 Z-score 산출
s59_candidates = ['59', 'Sensor_59', 'Sensor 59', 'sensor_59']
s59_col = next((c for c in df.columns if str(c).strip() in s59_candidates), None)

golden_mask = df['Chamber_ID'] != 'Etch_Ch03'
s59_median = df.loc[golden_mask, s59_col].median()
df['Sensor_59_Val'] = pd.to_numeric(df[s59_col], errors='coerce').fillna(s59_median)

g_mean = df.loc[golden_mask, 'Sensor_59_Val'].mean()
g_std = df.loc[golden_mask, 'Sensor_59_Val'].std(ddof=1)
df['Sensor_59_Zscore'] = np.round((df['Sensor_59_Val'] - g_mean) / g_std, 4)

# Spotfire 테이블 간 관계 연결(Marking 연동)용 고유 키 생성
if 'Lot_ID' not in df.columns:
    df['Lot_ID'] = [f"LOT_{(i // 25) + 1:03d}" for i in range(len(df))]
df['Wafer_ID'] = [f"WFR_{i + 1:04d}" for i in range(len(df))]
df['Chamber_Wafer_Seq'] = df.groupby('Chamber_ID').cumcount() + 1

# -------------------------------------------------------------------------
# [Mart 1] Lot별 SPC 수율 모니터링 마트
# -------------------------------------------------------------------------
lot_grp = df.groupby('Lot_ID', as_index=False).agg(
    Main_Chamber=('Chamber_ID', lambda x: x.mode()[0]),
    Wafer_Count=('is_defect', 'count'),
    Defect_Count=('is_defect', 'sum'),
    Avg_RF_Hours=('EdgeRing_RF_Hours', 'mean'),
    Max_S59_Zscore=('Sensor_59_Zscore', lambda x: x.abs().max())
)
lot_grp['Pass_Count'] = lot_grp['Wafer_Count'] - lot_grp['Defect_Count']
lot_grp['Yield_Pct'] = np.round((lot_grp['Pass_Count'] / lot_grp['Wafer_Count']) * 100.0, 2)
lot_grp['Avg_RF_Hours'] = np.round(lot_grp['Avg_RF_Hours'], 1)
lot_grp['Max_S59_Zscore'] = np.round(lot_grp['Max_S59_Zscore'], 2)

baseline_yield = lot_grp.iloc[:int(len(lot_grp) * 0.7)]['Yield_Pct']
cl_yield = np.round(baseline_yield.mean(), 2)
std_yield = baseline_yield.std(ddof=1)
lcl_yield = max(0.0, np.round(cl_yield - 3.0 * std_yield, 2))

lot_grp['SPC_CL'] = cl_yield
lot_grp['SPC_LCL'] = lcl_yield
lot_grp['SPC_Status'] = np.where(lot_grp['Yield_Pct'] < lcl_yield, 'OUT_OF_CONTROL', 'IN_CONTROL')

mart1_path = os.path.join(MART_DIR, "1_mart_lot_spc_yield.csv")
lot_grp.to_csv(mart1_path, index=False, encoding="utf-8-sig")
print(f"1. [Mart 1] Lot SPC 수율 마트 저장 완료: {len(lot_grp)} Lots (CL={cl_yield}%, LCL={lcl_yield}%)")

# -------------------------------------------------------------------------
# [Mart 2] 웨이퍼 FDC 센서 및 인터락 마스터 마트
# -------------------------------------------------------------------------
df['Defect_Label'] = np.where(df['is_defect'] == 1, 'Fail', 'Pass')
df['RF_Wear_Stage'] = pd.cut(
    df['EdgeRing_RF_Hours'],
    bins=[-1, 200, 350, 400, 9999],
    labels=['1_초기(0-200h)', '2_안정(200-350h)', '3_주의(350-400h)', '4_위험(>400h)']
)

cond_strict = df['EdgeRing_RF_Hours'] > 350.0
cond_optimal = (df['EdgeRing_RF_Hours'] > 400.0) & (df['Sensor_59_Zscore'].abs() > 1.5)
df['Interlock_Action'] = np.where(cond_optimal, 'HOLD_PM_REQUIRED', 'RUN')

mart2_cols = [
    'Wafer_ID', 'Lot_ID', 'Chamber_ID', 'Chamber_Wafer_Seq',
    'EdgeRing_RF_Hours', 'RF_Wear_Stage', 'Sensor_59_Val', 'Sensor_59_Zscore',
    'is_defect', 'Defect_Label', 'Interlock_Action'
]
mart2_path = os.path.join(MART_DIR, "2_mart_wafer_master.csv")
df[mart2_cols].to_csv(mart2_path, index=False, encoding="utf-8-sig")
print(f"2. [Mart 2] 웨이퍼 FDC 센서 마스터 마트 저장 완료: {len(df):,} Wafers")

# -------------------------------------------------------------------------
# [Mart 3] WM-811K(LSWMD.pkl) 실측 WBM 초고속 벡터 연산 추출 및 1:1 매핑
# -------------------------------------------------------------------------
lswmd_path = os.path.join(DATA_DIR, "LSWMD.pkl")
print("   -> WM-811K(LSWMD.pkl) 구버전 피클 호환 매핑 및 실측 데이터 로딩 중...")

sys.modules['pandas.indexes'] = pandas.core.indexes
sys.modules['pandas.indexes.base'] = pandas.core.indexes.base
sys.modules['pandas.indexes.range'] = pandas.core.indexes.range
sys.modules['pandas.indexes.numeric'] = pandas.core.indexes.base

class LegacyPandasUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("pandas.indexes"):
            module = module.replace("pandas.indexes", "pandas.core.indexes")
        if name in ("Int64Index", "Float64Index", "UInt64Index"):
            return pd.Index
        return super().find_class(module, name)

with open(lswmd_path, "rb") as f:
    df_wm = LegacyPandasUnpickler(f, encoding="latin1").load()

def extract_failure_label(val):
    if isinstance(val, (list, np.ndarray)):
        arr = np.array(val).flatten()
        return str(arr[0]).strip() if len(arr) > 0 else "unlabeled"
    return str(val).strip()

df_wm['clean_label'] = df_wm['failureType'].apply(extract_failure_label)
df_wm['map_rows'] = df_wm['waferMap'].apply(lambda m: m.shape[0])
df_wm['map_cols'] = df_wm['waferMap'].apply(lambda m: m.shape[1])

size_mask = (
    df_wm['map_rows'].between(35, 65) &
    df_wm['map_cols'].between(35, 65) &
    ((df_wm['map_rows'] - df_wm['map_cols']).abs() <= 5)
)

real_none_pool = df_wm[size_mask & (df_wm['clean_label'] == 'none')].reset_index()
real_edge_pool = df_wm[size_mask & (df_wm['clean_label'] == 'Edge-Ring')].reset_index()
real_loc_pool = df_wm[size_mask & (df_wm['clean_label'].isin(['Loc', 'Random']))].reset_index()

if len(real_none_pool) < 10 or len(real_edge_pool) < 5 or len(real_loc_pool) < 5:
    real_none_pool = df_wm[df_wm['clean_label'] == 'none'].head(30).reset_index()
    real_edge_pool = df_wm[df_wm['clean_label'] == 'Edge-Ring'].head(30).reset_index()
    real_loc_pool = df_wm[df_wm['clean_label'].isin(['Loc', 'Random'])].head(30).reset_index()

# 전체 불량 웨이퍼 100% + 정상 웨이퍼 체계적 추출(13매 간격)
defect_wafers = df[df['is_defect'] == 1].copy()
is_ch03_wear = (defect_wafers['Chamber_ID'] == 'Etch_Ch03') & (defect_wafers['EdgeRing_RF_Hours'] > 350.0)

defect_wafers['Map_Group'] = np.where(
    is_ch03_wear,
    '2_Ch03_열화_불량(Edge-Ring)',
    '3_기타_우발_불량(Loc/Random)'
)

normal_wafers = df[df['is_defect'] == 0].iloc[::13].copy()
normal_wafers['Map_Group'] = '1_정상_웨이퍼(Golden)'

sample_wafers = pd.concat([defect_wafers, normal_wafers], ignore_index=True)

selected_wm_rows = []
edge_idx, loc_idx, none_idx = 0, 0, 0
for _, w_row in sample_wafers.iterrows():
    if w_row['Map_Group'] == '2_Ch03_열화_불량(Edge-Ring)':
        selected_wm_rows.append(real_edge_pool.iloc[edge_idx % len(real_edge_pool)])
        edge_idx += 1
    elif w_row['Map_Group'] == '3_기타_우발_불량(Loc/Random)':
        selected_wm_rows.append(real_loc_pool.iloc[loc_idx % len(real_loc_pool)])
        loc_idx += 1
    else:
        selected_wm_rows.append(real_none_pool.iloc[none_idx % len(real_none_pool)])
        none_idx += 1

# NumPy 벡터 연산으로 웨이퍼 내부 유효 다이(Die) 좌표 고속 추출
die_dfs = []
for (_, w_row), wm_item in zip(sample_wafers.iterrows(), selected_wm_rows):
    wmap = wm_item['waferMap']
    n_rows, n_cols = wmap.shape
    cx, cy = (n_cols - 1) / 2.0, (n_rows - 1) / 2.0
    max_r = max(cx, cy) if max(cx, cy) > 0 else 1.0

    r_idx, c_idx = np.where(np.isin(wmap, [1, 2]))
    pixel_vals = wmap[r_idx, c_idx]

    dx = np.round(c_idx - cx).astype(int)
    dy = np.round(cy - r_idx).astype(int)
    r_norm = np.round(np.sqrt(dx**2 + dy**2) / max_r, 3)
    die_fail = (pixel_vals == 2).astype(int)

    df_w = pd.DataFrame({
        'Wafer_ID': w_row['Wafer_ID'],
        'Lot_ID': w_row['Lot_ID'],
        'Chamber_ID': w_row['Chamber_ID'],
        'Map_Group': w_row['Map_Group'],
        'WM811K_Orig_Index': int(wm_item['index']),
        'WM811K_Pattern': wm_item['clean_label'],
        'EdgeRing_RF_Hours': round(w_row['EdgeRing_RF_Hours'], 1),
        'Die_X': dx,
        'Die_Y': dy,
        'Radius_Norm': r_norm,
        'Wafer_Zone': np.where(r_norm >= 0.78, 'Edge_Zone(외곽)', 'Center_Zone(중앙)'),
        'Die_Status': np.where(die_fail == 1, 'Fail', 'Pass'),
        'Die_Fail_Code': die_fail
    })
    die_dfs.append(df_w)

df_die = pd.concat(die_dfs, ignore_index=True)
mart3_path = os.path.join(MART_DIR, "3_mart_wafer_map_die.csv")
df_die.to_csv(mart3_path, index=False, encoding="utf-8-sig")
print(f"3. [Mart 3] WM-811K 실측 WBM 마트 저장 완료: {len(df_die):,} Real Dies ({len(sample_wafers)} Wafers)")

# -------------------------------------------------------------------------
# [Mart 4] OEE-수율 트레이드오프 요약 마트
# -------------------------------------------------------------------------
ch03_mask = df['Chamber_ID'] == 'Etch_Ch03'
total_ch03_defects = int(df.loc[ch03_mask, 'is_defect'].sum())

tradeoff_scenarios = [
    ('1_No_Interlock', '사후 대응 (No Interlock)', pd.Series(False, index=df.index)),
    ('2_Strict_350h', '보수적 조기 차단 (Strict > 350h)', cond_strict),
    ('3_Optimal_Hybrid', '최적 멀티모달 (Optimal > 400h & S59)', cond_optimal),
]

tradeoff_rows = []
for code, label, mask in tradeoff_scenarios:
    ch03_defended = int(((df['is_defect'] == 1) & mask & ch03_mask).sum())
    ch03_rate = round((ch03_defended / total_ch03_defects) * 100.0, 1) if total_ch03_defects > 0 else 0.0
    ch03_false_hold = int(((df['is_defect'] == 0) & mask & ch03_mask).sum())
    all_false_hold = int(((df['is_defect'] == 0) & mask).sum())

    tradeoff_rows.append({
        'Scenario_Code': code,
        'Scenario_Label': label,
        'Ch03_Total_Defects': total_ch03_defects,
        'Ch03_Defended_Count': ch03_defended,
        'Ch03_Defense_Rate_Pct': ch03_rate,
        'Ch03_False_Hold_Count': ch03_false_hold,
        'All_Line_False_Hold_Count': all_false_hold
    })

df_tradeoff = pd.DataFrame(tradeoff_rows)
mart4_path = os.path.join(MART_DIR, "4_mart_interlock_tradeoff.csv")
df_tradeoff.to_csv(mart4_path, index=False, encoding="utf-8-sig")
print(f"4. [Mart 4] 인터락 OEE-수율 트레이드오프 마트 저장 완료: {len(df_tradeoff)} Scenarios")

# -------------------------------------------------------------------------
# 5. Spotfire 4단 드릴다운 미리보기 검증 대시보드 저장
# -------------------------------------------------------------------------
fig = plt.figure(figsize=(16, 10.5), dpi=300)
gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.22)
fig.suptitle('Day 9 Spotfire 현장형 4단계 드릴다운(SPC -> FDC -> 실측 WBM -> Interlock) 요약',
             fontsize=14, fontweight='bold', y=0.97)

ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(range(len(lot_grp)), lot_grp['Yield_Pct'], color='#2B5C8F', marker='o', markersize=3.5, linewidth=1.4, label='Lot 수율 (%)')
ax1.axhline(cl_yield, color='#2E7D32', linestyle='-.', linewidth=1.2, label=f'중심선 CL ({cl_yield:.1f}%)')
ax1.axhline(lcl_yield, color='#D9534F', linestyle='--', linewidth=1.4, label=f'관리 하한선 LCL ({lcl_yield:.1f}%)')
ooc_lots = lot_grp[lot_grp['SPC_Status'] == 'OUT_OF_CONTROL']
ax1.scatter(ooc_lots.index, ooc_lots['Yield_Pct'], color='#D9534F', s=45, zorder=5, label=f'SPC 이탈 Lot ({len(ooc_lots)}개)')
ax1.set_title('Step 1. [Mart 1] Lot별 수율 추이 및 SPC 이상 포착', fontsize=11, fontweight='bold')
ax1.set_xlabel('Lot 진행 순서')
ax1.set_ylabel('수율 (%)')
ax1.set_ylim(50, 105)
ax1.legend(loc='lower left', fontsize=8.5)
ax1.grid(True, linestyle=':', alpha=0.6)

ax2 = fig.add_subplot(gs[0, 1])
ch03_df = df[df['Chamber_ID'] == 'Etch_Ch03']
p_df = ch03_df[ch03_df['is_defect'] == 0]
f_df = ch03_df[ch03_df['is_defect'] == 1]
ax2.scatter(p_df['EdgeRing_RF_Hours'], p_df['Sensor_59_Val'], c='#5B9BD5', alpha=0.65, s=24, label=f'정상 ({len(p_df)}매)')
ax2.scatter(f_df['EdgeRing_RF_Hours'], f_df['Sensor_59_Val'], c='#D9534F', alpha=0.85, s=30, label=f'불량 ({len(f_df)}매)')
ax2.axvline(400, color='#333333', linestyle='--', linewidth=1.4, label='PM 임계점 (400h)')
ax2.axvspan(400, ch03_df['EdgeRing_RF_Hours'].max() + 10, color='#D9534F', alpha=0.08, label='위험 구간 (>400h)')
ax2.set_title('Step 2. [Mart 2] Etch_Ch03 RF Hours vs Sensor 59 센서 드리프트', fontsize=11, fontweight='bold')
ax2.set_xlabel('EdgeRing_RF_Hours (h)')
ax2.set_ylabel('Sensor 59 측정값')
ax2.legend(loc='upper left', fontsize=8.5)
ax2.grid(True, linestyle=':', alpha=0.6)

gs_wbm = gs[1, 0].subgridspec(1, 3, wspace=0.12)
wbm_titles = ['1) 정상 웨이퍼\n(Golden)', '2) Ch03 열화 (>350h)\n(Edge-Ring 불량)', '3) 기타 챔버 우발\n(Loc/Random 불량)']
wbm_groups = ['1_정상_웨이퍼(Golden)', '2_Ch03_열화_불량(Edge-Ring)', '3_기타_우발_불량(Loc/Random)']

for idx, (grp_name, sub_title) in enumerate(zip(wbm_groups, wbm_titles)):
    ax_w = fig.add_subplot(gs_wbm[0, idx])
    rep_wafer_id = df_die[df_die['Map_Group'] == grp_name]['Wafer_ID'].iloc[0]
    sub_die = df_die[df_die['Wafer_ID'] == rep_wafer_id]

    pass_die = sub_die[sub_die['Die_Fail_Code'] == 0]
    fail_die = sub_die[sub_die['Die_Fail_Code'] == 1]

    ax_w.scatter(pass_die['Die_X'], pass_die['Die_Y'], c='#A9DFBF', marker='s', s=7.5, edgecolors='none', label='Pass')
    ax_w.scatter(fail_die['Die_X'], fail_die['Die_Y'], c='#E74C3C', marker='s', s=7.5, edgecolors='none', label='Fail')

    max_coord = max(sub_die['Die_X'].abs().max(), sub_die['Die_Y'].abs().max()) + 1.0
    ax_w.set_aspect('equal')
    ax_w.set_xlim(-max_coord, max_coord)
    ax_w.set_ylim(-max_coord, max_coord)
    ax_w.set_xticks([])
    ax_w.set_yticks([])
    for spine in ax_w.spines.values():
        spine.set_visible(False)
    yield_w = (len(pass_die) / len(sub_die)) * 100.0
    ax_w.set_title(f"{sub_title}\n(Yield: {yield_w:.1f}%)", fontsize=9, fontweight='bold')

ax4 = fig.add_subplot(gs[1, 1])
x_pos = np.arange(len(df_tradeoff))
w = 0.35
b1 = ax4.bar(x_pos - w/2, df_tradeoff['Ch03_Defended_Count'], w, color='#2B5C8F', label='Ch03 불량 방어 (매)')
b2 = ax4.bar(x_pos + w/2, df_tradeoff['Ch03_False_Hold_Count'], w, color='#E67E22', label='Ch03 과잉 정지 (매)')
ax4.set_title('Step 4. [Mart 4] 인터락 전략별 불량 방어 vs 과잉 정지(OEE 손실)', fontsize=11, fontweight='bold')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(['No Interlock\n(사후 대응)', 'Strict > 350h\n(조기 차단)', 'Optimal Hybrid\n(RF + S59)'], fontsize=9)
ax4.set_ylabel('웨이퍼 수 (매)')
ax4.set_ylim(0, max(total_ch03_defects * 1.25, 20))
ax4.legend(loc='upper left', fontsize=8.5)
ax4.grid(True, axis='y', linestyle=':', alpha=0.6)

for bar in b1:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f"{int(bar.get_height())}매", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#2B5C8F')
for bar in b2:
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f"{int(bar.get_height())}매", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#E67E22')

summary_png = os.path.join(RESULTS_DIR, "day9_spotfire_datamart_summary.png")
plt.savefig(summary_png, dpi=300)
plt.close()
print(f"[Day 9 완료] Spotfire 마트 4종 및 요약 대시보드 저장 완료 -> {summary_png}")
