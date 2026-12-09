import os
import numpy as np #행렬, 난수 계산
import pandas as pd # 엑셀 표 계산
from scipy.stats import chi2_contingency # 분할표 기반 카이제곱 검정

# KNN Imputer으로 정제한 통합 데이터 로드
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "integrated_fab_data.csv")
df = pd.read_csv(data_path)

# 정상(-1) -> 1, 불량(1) -> 0 으로 변환한 'is_pass' 컬럼 추가 (수율 계산용)
df['is_pass'] = (df['Pass/Fail'] == -1).astype(int)

# SPC(Statistical Process Control, 통계적 공정 관리) 이중 경보 모니터링
# 2-Sigma 조기 경보선(Warning Limit): 미세 전조 증상(Drift) 선제 포착
# 3-Sigma 관리 하한선(LCL, Lower Control Limit): 즉각 조치 한계선

# 'Lot_ID'별로 그룹화하여 'is_pass' 평균에 100을 곱한 Lot별 수율(%) 시리즈 생성
lot_yield = df.groupby('Lot_ID')['is_pass'].mean()*100

# 초반 정상 가동 구간(LOT_001 ~ LOT_040)을 기준선(Baseline)으로 설정하여 평균과 표준편차 산출
baseline = lot_yield.iloc[:40] # 40까지 수율이 안정된 범위
mean_yield = baseline.mean()
std_yield = baseline.std()

# 2-Sigma 계산
warning_limit = mean_yield - (2*std_yield)

# 3-Sigma 조치 하한선(LCL) 계산
lcl = mean_yield - (3*std_yield)

# 전조 경보 구간(Warning Limit 미만 ~ LCL 이상) 및 관리 한계 이탈 구간(LCL 미만) 필터링 // 수율 계산이므로 UCL 고려 x
early_warning_lots = lot_yield[(lot_yield < warning_limit) & (lot_yield >= lcl)]
ooc_lots = lot_yield[lot_yield < lcl] # Out-of-Control Lot

print("SPC(통계적 공정 관리) 이중 경보 모니터링 결과")
print(f"정상 기준 수율 평균: {mean_yield:.2f}%")
print(f"2-Sigma 조기 경보선(Warning Limit): {warning_limit:.2f}% | 3-Sigma 관리 하한선(LCL): {lcl:.2f}%")
print(f"전조 경보(Warning) 감지 Lot 수: {len(early_warning_lots)}개")
if len(early_warning_lots) > 0:
    print(f"  -> 최초 전조 증상 포착 Lot: {early_warning_lots.index[0]} ({early_warning_lots.iloc[0]:.1f}%)")

print(f"관리 한계 이탈(OOC) Lot 수: {len(ooc_lots)}개")
if len(ooc_lots) > 0:
print(f" -> 최초 관리 한계 이탈 Lot: {ooc_lots.index[0]} ({ooc_lots.iloc[0]:.1f}%)")


# 카이제곱 검정(Chi-square test)을 통한 불량 유발 설비 범위 한정(Scope Isolation)

# 행 : 'Chamber_ID'(식각 챔버 번호), 열 : 'Pass/Fail'(정상/불량 여부)인 교차표 생성
ct_chamber = pd.crosstab(df['Chamber_ID'], df['Pass/Fail']) # contingency table

# 교차표를 입력하여 카이제곱 검정 실행 : chi2, p_val(유의확률), dof(자유도), expected(기대빈도)
chi2, p_val, dof, expected = chi2_contingency(ct_chamber)

print("\n 챔버별 정상/불량 분할표 및 카이제곱 검정 결과")
print(ct_chamber)
print(f"\nChi-square(카이제곱) 통계량: {chi2:.2f} | p-value(유의확률): {p_val:.4e}")

# 유의확률(p_val)이 0.01보다 작으면 통계적으로 유의미한 설비 편중 판정
if p_val<0.01: # 챔버별 불량률(%) 계산
    fail_rate_by_chamber = (ct_chamber[1] / (ct_chamber[-1] + ct_chamber[1])) * 100 # 전체분의 불량 웨이퍼 수 계산
    worst_chamber = fail_rate_by_chamber.idxmax() # 최다 불량 챔버 추출
    print(f"-> 특정 챔버에 불량이 통계적으로 유의미하게 집중됨 (p < 0.01)")
    print(f"-> 핵심 혐의 설비: {worst_chamber} (불량률: {fail_rate_by_chamber[worst_chamber]:.3f}%)")
else:
    print("-> 설비 간 차이 없음")
