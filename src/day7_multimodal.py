import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

# 한글 폰트 및 마이너스 기호 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 1. 경로 설정 및 데이터 로드 (센서 로그 + 웨이퍼 빈 맵)
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)

fab_path = os.path.join(data_dir, "integrated_fab_data.csv")
df_fab = pd.read_csv(fab_path)

# 타겟(불량 여부) 컬럼 자동 탐색 및 0(정상)/1(불량) 표준화
target_candidates = ['is_defect', 'Pass/Fail', 'Defect', 'defect', 'Label', 'label', 'target', 'Fail']
target_col = next((c for c in target_candidates if c in df_fab.columns), None)
if target_col is None:
    raise KeyError(f" 불량 라벨 컬럼을 찾을 수 없습니다. 컬럼 확인: {list(df_fab.columns[:5])} ... {list(df_fab.columns[-5:])}")

raw_target = df_fab[target_col]
if pd.api.types.is_numeric_dtype(raw_target):
    # SECOM 원본(-1: 정상, 1: 불량) 및 0/1 포맷 모두 0/1로 통일
    df_fab['is_defect'] = (raw_target == 1).astype(int)
else:
    df_fab['is_defect'] = raw_target.astype(str).str.strip().str.lower().isin(['1', 'fail', 'defect', 'true', 'yes']).astype(int)

print(f"감지된 타겟 컬럼: '{target_col}' -> 전체 불량 수: {df_fab['is_defect'].sum()}매 / {len(df_fab)}매")

# Sensor 59 컬럼명 자동 확인 ('59', 'Sensor_59' 등 대응)
s59_candidates = ['59', 'Sensor_59', 'Sensor 59', 'sensor_59']
s59_col = next((c for c in df_fab.columns if str(c).strip() in s59_candidates), None)
if s59_col is None:
    raise KeyError(" Sensor 59 컬럼을 찾을 수 없습니다.")

# 웨이퍼 맵(.pkl) 로드
pkl_candidates = [
    os.path.join(data_dir, "wm811k_labeled_subset.pkl"),
    os.path.join(data_dir, "LSWMD.pkl")
]
pkl_path = next((p for p in pkl_candidates if os.path.exists(p)), None)
if pkl_path is None:
    found = glob.glob(os.path.join(data_dir, "*.pkl"))
    if not found:
        raise FileNotFoundError(f" {data_dir} 폴더에서 .pkl 파일을 찾을 수 없습니다.")
    pkl_path = found[0]

df_wm = pd.read_pickle(pkl_path)

def extract_label(val):
    if isinstance(val, (list, np.ndarray)):
        if len(val) == 0:
            return "unlabeled"
        while isinstance(val, (list, np.ndarray)) and len(val) > 0:
            val = val[0]
    return str(val).strip() if val is not None else "unlabeled"

label_col = 'failureType' if 'failureType' in df_wm.columns else df_wm.columns[-1]
map_col = 'waferMap' if 'waferMap' in df_wm.columns else df_wm.columns[0]
df_wm['clean_label'] = df_wm[label_col].apply(extract_label)

# 스트리밍 매칭용 웨이퍼 맵 풀(Pool) 구성
edge_maps = df_wm[df_wm['clean_label'].str.lower() == 'edge-ring'][map_col].tolist()
other_defect_maps = df_wm[df_wm['clean_label'].str.lower().isin(['loc', 'random', 'scratch'])][map_col].tolist()
normal_maps = df_wm[df_wm['clean_label'].str.lower() == 'none'][map_col].tolist()

# 2. [Modality 1] 정상 챔버군 기반 실시간 센서 이상 감지기 사전 학습 (No Leakage)
train_df = df_fab[df_fab['Chamber_ID'] != 'Etch_Ch03'].copy()
test_stream_df = df_fab[df_fab['Chamber_ID'] == 'Etch_Ch03'].sort_values('EdgeRing_RF_Hours').reset_index(drop=True)

# 수치형 피처 선택 (원본 타겟 컬럼 제외)
exclude_cols = {'Wafer_ID', 'Lot_ID', 'Chamber_ID', 'is_defect', target_col, 'Timestamp', 'Date'}
feature_cols = [c for c in train_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(train_df[c])]

X_train = train_df[feature_cols].fillna(train_df[feature_cols].median())
y_train = train_df['is_defect'].astype(int)

pos_count = max(1, int(y_train.sum()))
neg_count = max(1, int((y_train == 0).sum()))

sensor_model = XGBClassifier(
    n_estimators=120,
    max_depth=4,
    learning_rate=0.05,
    scale_pos_weight=neg_count / pos_count,
    random_state=42,
    eval_metric='logloss'
)
sensor_model.fit(X_train, y_train)

# 정상 챔버군 기준 Sensor 59 기준선(Baseline) 산출
s59_baseline_mean = train_df[s59_col].mean()
s59_baseline_std = train_df[s59_col].std()

# 3. [Modality 2] 실시간 웨이퍼 맵 공간 패턴(Edge-Ring) 추출기
def compute_edge_ring_spatial_score(wmap):
    """웨이퍼 맵 행렬에서 외곽(r >= 0.80) 불량 밀도와 중심 대비 집중도를 0~1 점수로 반환"""
    wmap = np.array(wmap)
    h, w = wmap.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    max_r = max(cy, cx)
    if max_r == 0:
        return 0.0, 0.0

    y_idx, x_idx = np.indices((h, w))
    r_norm = np.sqrt(((y_idx - cy) / max_r) ** 2 + ((x_idx - cx) / max_r) ** 2)

    valid = (wmap == 1) | (wmap == 2)
    defect = (wmap == 2)

    outer_mask = valid & (r_norm >= 0.80)
    inner_mask = valid & (r_norm < 0.70)

    outer_rate = defect[outer_mask].mean() if outer_mask.sum() > 0 else 0.0
    inner_rate = defect[inner_mask].mean() if inner_mask.sum() > 0 else 0.0

    contrast = max(0.0, outer_rate - inner_rate)
    spatial_score = min(1.0, (outer_rate * 1.5) + (contrast * 1.2))
    return float(outer_rate * 100.0), float(spatial_score)

# 4. 실시간 멀티모달 추론 및 Closed-Loop 설비 제어 시뮬레이션 루프
print("=" * 78)
print(" [Defect Agent - Real-Time Closed-Loop Simulator] Etch_Ch03 스트리밍 시작")
print("=" * 78)

rng = np.random.default_rng(42)
train_medians = train_df[feature_cols].median()

logs = []
hold_triggered = False
hold_step_idx = None
warning_step_idx = None

for idx, row in test_stream_df.iterrows():
    rf_hours = float(row['EdgeRing_RF_Hours'])
    s59_val = float(row[s59_col]) if pd.notna(row[s59_col]) else float(s59_baseline_mean)
    actual_defect = int(row['is_defect'])

    # (1) Modality 1: 실시간 센서 위험도 추론
    x_curr = row[feature_cols].fillna(train_medians).to_frame().T.astype(float)
    xgb_prob = float(sensor_model.predict_proba(x_curr)[0, 1])
    s59_z = max(0.0, (s59_val - s59_baseline_mean) / (s59_baseline_std + 1e-6))

    rf_risk = np.clip((rf_hours - 300.0) / 150.0, 0.0, 1.0)
    s59_risk = np.clip(s59_z / 2.0, 0.0, 1.0)
    sensor_fusion_score = 0.45 * rf_risk + 0.30 * s59_risk + 0.25 * xgb_prob

    # (2) Modality 2: 가상 계측(WBM) 웨이퍼 맵 매칭 및 공간 스캔
    if actual_defect == 1 and rf_hours > 350:
        wmap = edge_maps[rng.integers(0, len(edge_maps))]
    elif actual_defect == 1:
        wmap = other_defect_maps[rng.integers(0, len(other_defect_maps))]
    else:
        wmap = normal_maps[rng.integers(0, len(normal_maps))]

    outer_defect_pct, spatial_score = compute_edge_ring_spatial_score(wmap)

    # (3) Multimodal Reasoning: 센서 + 공간 결함 융합 지수
    multimodal_risk = 0.55 * sensor_fusion_score + 0.45 * spatial_score

    # (4) Closed-Loop 의사결정 상태 머신 (State Machine)
    status = "NORMAL"
    action = "PASS"

    if not hold_triggered:
        if rf_hours > 350.0 and warning_step_idx is None:
            warning_step_idx = idx
            status = "WARNING"
            action = "PROACTIVE_PM_ALERT"
            print(f" [Wafer #{idx+1:03d} | RF: {rf_hours:6.1f}h | S59: {s59_val:5.2f}] "
                  f"가설 수립: Edge Ring 마모 구간 진입 -> 선제 PM 일정 예약 발령")

        if (rf_hours > 400.0) and (s59_val > s59_baseline_mean or xgb_prob > 0.5) and (spatial_score >= 0.45 or multimodal_risk >= 0.65):
            hold_triggered = True
            hold_step_idx = idx
            status = "CRITICAL_HOLD"
            action = "EQUIPMENT_HOLD"
            print("-" * 78)
            print(f"  [EQUIPMENT HOLD 발동! | Wafer #{idx+1:03d} | RF: {rf_hours:6.1f}h]")
            print(f"   ├─ 근거 1 (설비 수명): EdgeRing_RF_Hours = {rf_hours:.1f}h (임계치 400h 초과)")
            print(f"   ├─ 근거 2 (공정 센서): Sensor 59 = {s59_val:.2f} (기준선 {s59_baseline_mean:.2f} 대비 상승)")
            print(f"   ├─ 근거 3 (공간 계측): WBM 최외곽(r>=0.8) 불량률 = {outer_defect_pct:.1f}% (Edge-Ring 확진)")
            print(f"   └─ 조치 완료: 후속 웨이퍼 투입 자동 차단 (Multimodal Risk = {multimodal_risk:.3f})")
            print("-" * 78)
    else:
        status = "BLOCKED_BY_HOLD"
        action = "PREVENTED"

    logs.append({
        'step': idx + 1,
        'rf_hours': rf_hours,
        's59_val': s59_val,
        'xgb_prob': xgb_prob,
        'outer_defect_pct': outer_defect_pct,
        'sensor_score': sensor_fusion_score,
        'spatial_score': spatial_score,
        'multimodal_risk': multimodal_risk,
        'actual_defect': actual_defect,
        'status': status,
        'action': action
    })

df_sim = pd.DataFrame(logs)

# 5. 폐쇄 루프(Closed-Loop) 제어 정량 효과 정산
total_defects_before = int(df_sim['actual_defect'].sum())
if hold_step_idx is not None:
    after_hold_df = df_sim.iloc[hold_step_idx + 1:]
    prevented_wafers = len(after_hold_df)
    prevented_defects = int(after_hold_df['actual_defect'].sum())
    prevention_rate = (prevented_defects / total_defects_before * 100.0) if total_defects_before > 0 else 0.0
else:
    prevented_wafers, prevented_defects, prevention_rate = 0, 0, 0.0

print("\n[Day 7 Closed-Loop 제어 시뮬레이션 최종 성과]")
print(f"• Etch_Ch03 전체 웨이퍼 수          : {len(df_sim)}매 (기존 누적 불량: {total_defects_before}매)")
if hold_step_idx is not None:
    print(f"• EQUIPMENT HOLD 발동 시점         : {hold_step_idx + 1}번째 웨이퍼 (RF {df_sim.loc[hold_step_idx, 'rf_hours']:.1f}h)")
print(f"• 인터락 이후 투입 차단 웨이퍼 수  : {prevented_wafers}매")
print(f"• 사전 예방된 불량(Scrap) 웨이퍼   : {prevented_defects}매 (전체 불량의 {prevention_rate:.1f}% 방어)")

# 6. 실시간 멀티모달 제어 타임라인 대시보드 저장
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), dpi=300, sharex=True)
fig.suptitle('Day 7 실시간 멀티모달 Closed-Loop 결함 제어 시뮬레이션 (Etch_Ch03)',
             fontsize=14, fontweight='bold', y=0.97)

ax1.plot(df_sim['step'], df_sim['rf_hours'], color='#2B5C8F', linewidth=2.0, label='EdgeRing_RF_Hours (누적 가동시간)')
ax1.axhline(350, color='#F0AD4E', linestyle='--', linewidth=1.3, label='350h Warning 기준선')
ax1.axhline(400, color='#D9534F', linestyle='--', linewidth=1.5, label='400h Hard Interlock 기준선')

if warning_step_idx is not None:
    ax1.scatter(warning_step_idx + 1, df_sim.loc[warning_step_idx, 'rf_hours'],
                color='#F0AD4E', s=90, zorder=5, label='PROACTIVE PM ALERT 발령')

if hold_step_idx is not None:
    hold_x = hold_step_idx + 1
    hold_y = df_sim.loc[hold_step_idx, 'rf_hours']
    ax1.scatter(hold_x, hold_y, color='#D9534F', marker='X', s=160, zorder=6, label='EQUIPMENT HOLD 발동 지점')
    ax1.axvspan(hold_x, len(df_sim), color='#5CB85C', alpha=0.15,
                label=f'인터락 방어 구간 (불량 {prevented_defects}매 폐기 예방)')

ax1.set_ylabel('EdgeRing_RF_Hours (h)', fontsize=11, fontweight='bold')
ax1.set_title('1) 실시간 설비 수명 추적 및 EQUIPMENT HOLD 자동 차단 시점', fontsize=11.5, fontweight='bold')
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper left', fontsize=9, ncol=2)

ax2.plot(df_sim['step'], df_sim['sensor_score'], color='#5B9BD5', alpha=0.75, linewidth=1.3, label='Modality 1: 센서 융합 위험도 (RF + S59 + XGB)')
ax2.plot(df_sim['step'], df_sim['spatial_score'], color='#9B59B6', alpha=0.75, linewidth=1.3, label='Modality 2: 웨이퍼 맵 Edge-Ring 공간 지수')
ax2.plot(df_sim['step'], df_sim['multimodal_risk'], color='#D9534F', linewidth=2.2, label='최종 멀티모달 통합 위험 지수 (Multimodal Risk)')

if hold_step_idx is not None:
    ax2.axvline(hold_step_idx + 1, color='#D9534F', linestyle='-.', linewidth=1.5)
    ax2.axvspan(hold_step_idx + 1, len(df_sim), color='#5CB85C', alpha=0.15)

ax2.set_xlabel('Etch_Ch03 웨이퍼 투입 순서 (Wafer Sequence)', fontsize=11, fontweight='bold')
ax2.set_ylabel('위험도 지수 (0.0 ~ 1.0)', fontsize=11, fontweight='bold')
ax2.set_title('2) 멀티모달 추론(센서 로그 + 웨이퍼 공간 맵 결합) 기반 실시간 리스크 추이', fontsize=11.5, fontweight='bold')
ax2.set_ylim(-0.05, 1.08)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='upper left', fontsize=9, ncol=2)

plt.tight_layout(rect=[0, 0.02, 1, 0.94])
out_path = os.path.join(results_dir, "day7_multimodal_closed_loop.png")
plt.savefig(out_path, dpi=300)
plt.close()

print(f"멀티모달 제어 대시보드 저장 완료: {out_path}")
