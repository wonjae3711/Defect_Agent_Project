import os
import numpy as np
import pandas as pd

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "integrated_fab_data.csv")
df = pd.read_csv(data_path)

# Cpk 비교를 위한 그룹 분리

df_ch03 = df[df['Chamber_ID'] == 'Etch_Ch03'].copy()
df_normal_ch = df[df['Chamber_ID'] != 'Etch_Ch03'].copy()

print(f"정상 챔버군 웨이퍼 수 : {len(df_normal_ch)}장 | Etch_Ch03 웨이퍼 수:{len(df_ch03)}장")

# Cpk 계산 함수 정의 및 챔버 간 비교

def calculate_cpk(data, usl, lsl):
mean = data.mean()
    std = data.std(ddof=1) #sigma / 공정산포 N-1

cpu = (usl - mean) / (3*std)
cpl = (mean - lsl) / (3*std)

return min(cpu, cpl)

USL = 500.0 #가동 시간
LSL = 0.0


cpk_normal = calculate_cpk(df_normal_ch['EdgeRing_RF_Hours'], USL, LSL)
cpk_ch03 = calculate_cpk(df_ch03['EdgeRing_RF_Hours'], USL, LSL)

print("\n EdgeRing_RF_Hours 공정능력지수(Cpk) 비교")
print(f"정상 챔버군(Ch01,02,04) | 평균 : {df_normal_ch['EdgeRing_RF_Hours'].mean():.2f}h | Cpk : {cpk_normal:.4f}")
print(f"불량 챔버 (Etch_Ch03) | 평균 : {df_ch03['EdgeRing_RF_Hours'].mean(): .2f}h | Cpk : {cpk_ch03 : .4f}")

# 구간별 불량률 분석 및 잔여수명(RUL) 기반 선제적 PM 교체 기준 산출

bins = [0,100,200,300,400,500,600]
df_ch03['RF_Hour_Bin'] = pd.cut(df_ch03['EdgeRing_RF_Hours'], bins=bins)
df_ch03['is_defect'] = (df_ch03['Pass/Fail'] == 1).astype(int) # 불리언 값을 정수값으로 형변환

bin_summary = df_ch03.groupby('RF_Hour_Bin', observed=False)['is_defect'].agg(['count', 'mean']) #표본 수, 평균 함께 구하기
bin_summary['defect_rate(%)'] = bin_summary['mean']*100 #불량률 계산

print("\n Etch_Ch03 사용 시간 구간별 불량률 추이")
print(bin_summary[['count', 'defect_rate(%)']].round(2)) #mean제외 출력

CRITICAL_THRESHOLD = 350.0 #PM 임계치 설정
over_threshold_df = df_ch03[df_ch03['EdgeRing_RF_Hours'] > CRITICAL_THRESHOLD] # PM 넘은 웨이퍼들 dataframe 구성
first_alert_lot = over_threshold_df['Lot_ID'].iloc[0] #PM 넘은 첫번째 lot 추출
first_alert_hours = over_threshold_df['EdgeRing_RF_Hours'].iloc[0]

preventable_defects = len(df_ch03[(df_ch03['EdgeRing_RF_Hours'] > 400.0) & (df_ch03['Pass/Fail'] == 1)])

print(f"\n Etch_Ch03 선제적 PM 경보 감사(Audit) 및 예방 효과 ")
print(f" [PM 경고 포착] 최초 350h 초과 시점 : {first_alert_lot} (누적 {first_alert_hours:.2f}h)")
print(f"임계 수명(350h) 초과 방치 웨이퍼 : 총 {len(over_threshold_df)}장 / {len(df_ch03)}장")
print(f"️선제 교체 시 예방 가능 불량 : 총 {preventable_defects}장 (불량률 80~100% 구간 원천 차단)")
