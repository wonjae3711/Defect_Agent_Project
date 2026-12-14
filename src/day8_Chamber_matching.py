import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 한글 폰트 및 마이너스 기호 깨짐 방지
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 경로 설정 및 통합 데이터 로드
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)

fab_path = os.path.join(data_dir, "integrated_fab_data.csv")
df_fab = pd.read_csv(fab_path).copy()

# 불량 라벨(is_defect) 및 Sensor 59 컬럼 표준화
target_candidates = ['is_defect', 'Pass/Fail', 'Defect', 'defect', 'Label', 'label', 'target', 'Fail']
target_col = next((c for c in target_candidates if c in df_fab.columns), None)

raw_target = df_fab[target_col]
if pd.api.types.is_numeric_dtype(raw_target):
    df_fab['is_defect'] = (raw_target == 1).astype(int)
else:
    df_fab['is_defect'] = raw_target.astype(str).str.strip().str.lower().isin(
        ['1', 'fail', 'defect', 'true', 'yes']
    ).astype(int)

s59_candidates = ['59', 'Sensor_59', 'Sensor 59', 'sensor_59']
s59_col = next((c for c in df_fab.columns if str(c).strip() in s59_candidates), None)
if s59_col is None:
    raise ValueError("데이터에서 Sensor 59 컬럼을 찾을 수 없습니다.")

# 정상 챔버(Ch01, 02, 04) 기준 Sensor 59 정상 범위(평균, 표준편차) 산출
golden_df = df_fab[df_fab['Chamber_ID'] != 'Etch_Ch03'].copy()
s59_median = golden_df[s59_col].median()

df_fab[s59_col] = df_fab[s59_col].fillna(s59_median)
golden_s59 = golden_df[s59_col].fillna(s59_median)

g_mean = golden_s59.mean()
g_std = golden_s59.std(ddof=1)

# 전체 라인(1,567매)에 대해 Sensor 59 Z-score 계산
df_fab['s59_zscore'] = (df_fab[s59_col] - g_mean) / g_std

# 3가지 인터락 정의
# 1: No Interlock (정기 PM 500h까지 인터락 미적용)
cond_no_interlock = pd.Series(False, index=df_fab.index)

# 2: Strict (단순 가동 시간 350h 초과 시 일괄 차단)
cond_strict = df_fab['EdgeRing_RF_Hours'] > 350.0

# 3: Optimal (400h 물리적 열화 구간 AND Sensor 59 실시간 드리프트 이탈 결합)
#   * 데이터 특성에 따라 Z-score 임계값(예: 1.5 ~ 2.0)을 조정하면 방어율/False Hold 세부 튜닝 가능
z_threshold = 1.5
cond_optimal = (df_fab['EdgeRing_RF_Hours'] > 400.0) & (df_fab['s59_zscore'].abs() > z_threshold)

scenarios = [
    ("1) 사후 대응\n(No Interlock)", cond_no_interlock),
    ("2) 보수적 조기 차단\n(Strict > 350h)", cond_strict),
    ("3) 최적 멀티모달\n(Optimal > 400h & S59)", cond_optimal),
]

# Etch_Ch03 및 전체 라인(4개 챔버) 정량 평가 함수
ch03_df = df_fab[df_fab['Chamber_ID'] == 'Etch_Ch03']
total_ch03_defects = int(ch03_df['is_defect'].sum())

eval_rows = []
for name, hold_mask in scenarios:
    ch03_hold = hold_mask[df_fab['Chamber_ID'] == 'Etch_Ch03']

    # Etch_Ch03 내 실제 불량인데 인터락으로 사전 방어(HOLD)한 매수
    prevented_defects = int(((ch03_df['is_defect'] == 1) & ch03_hold).sum())
    defense_rate = (prevented_defects / total_ch03_defects * 100.0) if total_ch03_defects > 0 else 0.0

    # Etch_Ch03 내 실제 정상인데 과잉 정지(False Hold)한 매수
    false_holds_ch03 = int(((ch03_df['is_defect'] == 0) & ch03_hold).sum())

    # 전체 4개 챔버(1,567매) 기준 오작동(False Alarm) 매수
    false_holds_all = int(((df_fab['is_defect'] == 0) & hold_mask).sum())

    eval_rows.append({
        '시나리오': name.replace('\n', ' '),
        'Ch03_전체불량': total_ch03_defects,
        '불량_방어_매수': prevented_defects,
        '불량_방어율(%)': round(defense_rate, 1),
        'Ch03_과잉정지(False_Hold)': false_holds_ch03,
        '전체라인_과잉정지(1567매)': false_holds_all
    })

df_eval = pd.DataFrame(eval_rows)

print("\n[다중 챔버 확장 및 OEE-수율 트레이드오프 정량 평가 결과]")
print(f"• 전체 분석 웨이퍼 수: {len(df_fab):,}매 (Etch_Ch01 ~ Etch_Ch04)")
print(f"• Etch_Ch03 총 불량 매수: {total_ch03_defects}매\n")
print(df_eval.to_string(index=False))

# 결과 표 저장
csv_out = os.path.join(results_dir, "day8_tradeoff_summary.csv")
df_eval.to_csv(csv_out, index=False, encoding="utf-8-sig")

# OEE-수율 트레이드오프 직관적 비교 시각화 저장
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
fig.suptitle('Etch 라인 인터락 시나리오별 불량 방어 수율 vs 과잉 정지(OEE 손실) 트레이드오프',
             fontsize=13, fontweight='bold', y=0.98)

labels = [s[0] for s in scenarios]
defended_counts = df_eval['불량_방어_매수'].values
defense_rates = df_eval['불량_방어율(%)'].values
false_holds = df_eval['Ch03_과잉정지(False_Hold)'].values

# 패널 1: 불량 방어 매수 및 방어율(%)
ax1 = axes[0]
bars1 = ax1.bar(labels, defended_counts, color=['#95A5A6', '#F0AD4E', '#2B5C8F'], width=0.52, alpha=0.9)
ax1.set_title('1) Etch_Ch03 불량 유출 방어 성과 (수율 보호)', fontsize=11.5, fontweight='bold')
ax1.set_ylabel('사전 방어 불량 웨이퍼 수 (매)', fontsize=10)
ax1.set_ylim(0, max(total_ch03_defects * 1.22, 10))
ax1.grid(True, axis='y', linestyle=':', alpha=0.6)

for bar, cnt, rate in zip(bars1, defended_counts, defense_rates):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5,
             f"{cnt}매\n({rate:.1f}%)", ha='center', va='bottom', fontsize=9.5, fontweight='bold')

# 패널 2: 정상 웨이퍼 과잉 정지(False Hold) 매수
ax2 = axes[1]
bars2 = ax2.bar(labels, false_holds, color=['#95A5A6', '#D9534F', '#5CB85C'], width=0.52, alpha=0.9)
ax2.set_title('2) 정상 웨이퍼 과잉 정지 건수 (OEE 가동률 손실)', fontsize=11.5, fontweight='bold')
ax2.set_ylabel('과잉 정지(False Hold) 웨이퍼 수 (매)', fontsize=10)
ax2.set_ylim(0, max(max(false_holds) * 1.25, 10))
ax2.grid(True, axis='y', linestyle=':', alpha=0.6)

for bar, fh in zip(bars2, false_holds):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
             f"{fh}매", ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout(rect=[0, 0.02, 1, 0.92])
png_out = os.path.join(results_dir, "day8_tradeoff_analysis.png")
plt.savefig(png_out, dpi=300)
plt.close()
