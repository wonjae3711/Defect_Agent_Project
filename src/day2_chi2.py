import os
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

# 1. Day 1에서 KNN Imputer(K-Nearest Neighbors Imputer,
# K-최근접 이웃 결측치 대치 알고리즘)로 정제한 통합 데이터 로드
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "integrated_fab_data.csv")
df = pd.read_csv(data_path)

# 정상(-1) -> 1, 불량(1) -> 0 으로 변환한 'is_pass' 컬럼 추가 (수율 계산용)
df['is_pass'] = (df['Pass/Fail'] == -1).astype(int)


# -----------------------------------------------------------------------------
# [Step 1] SPC(Statistical Process Control, 통계적 공정 관리) 이중 경보 모니터링
#          - 2-Sigma 조기 경보선(Warning Limit): 미세 전조 증상(Drift) 선제 포착
#          - 3-Sigma 관리 하한선(LCL, Lower Control Limit): 즉각 조치 한계선
# -----------------------------------------------------------------------------

# 'Lot_ID'별로 그룹화하여 'is_pass' 평균에 100을 곱한 Lot별 수율(%) 시리즈 생성
lot_yield = df.groupby('Lot_ID')['is_pass'].mean()*100

# 초반 정상 가동 구간(LOT_001 ~ LOT_040)을 기준선(Baseline)으로 설정하여 평균과 표준편차 산출
baseline = lot_yield.iloc[:40]
mean_yield = baseline.mean()
std_yield = baseline.std()

# 2-Sigma 조기 경보 하한선(Warning Limit) 계산
warning_limit = mean_yield - (2*std_yield)

# 3-Sigma 조치 하한선(LCL, Lower Control Limit, 관리 하한) 계산 (공식: 평균 - 3 * 표준편차)
lcl = mean_yield - (3*std_yield)# 여기에 코드 작성

# 전조 경보 구간(Warning Limit 미만 ~ LCL 이상) 및 관리 한계 이탈 구간(LCL 미만) 필터링 // 수율 계산이므로 UCL 고려 x
early_warning_lots = lot_yield[(lot_yield < warning_limit) & (lot_yield >= lcl)]
ooc_lots = lot_yield[lot_yield < lcl]  # OOC(Out-of-Control, 관리 한계 이탈) Lot

print("---[Step 1] SPC(통계적 공정 관리) 이중 경보 모니터링 결과 ---")
print(f"정상 기준 수율 평균: {mean_yield:.2f}%")
print(f"2-Sigma 조기 경보선(Warning Limit): {warning_limit:.2f}% | 3-Sigma 관리 하한선(LCL): {lcl:.2f}%")
print(f"전조 경보(Warning) 감지 Lot 수: {len(early_warning_lots)}개")
if len(early_warning_lots) > 0:
    print(f"  -> 최초 전조 증상 포착 Lot: {early_warning_lots.index[0]} ({early_warning_lots.iloc[0]:.1f}%)")
print(f"관리 한계 이탈(OOC) Lot 수: {len(ooc_lots)}개")
if len(ooc_lots) > 0:
    print(f"  -> 최초 관리 한계 이탈 Lot: {ooc_lots.index[0]} ({ooc_lots.iloc[0]:.1f}%)")


# -----------------------------------------------------------------------------
# [Step 2] 카이제곱 검정(Chi-square test)을 통한 불량 유발 설비 범위 한정(Scope Isolation)
# -----------------------------------------------------------------------------

# 'Chamber_ID'(식각 챔버 번호), 열은 'Pass/Fail'(정상/불량 여부)인 교차표(분할표) 생성
ct_chamber = pd.crosstab(df['Chamber_ID'], df['Pass/Fail'])

# 교차표(ct_chamber)를 입력하여 카이제곱 검정 실행, chi2_contingency(교차표) 함수는 chi2, p_val, dof(자유도), expected(기대빈도) 4개를 반환
chi2, p_val, dof, expected = chi2_contingency(ct_chamber)

print("\n--- [Step 2] 챔버별 정상/불량 분할표 및 카이제곱 검정 결과 ---")
print(ct_chamber)
print(f"\nChi-square(카이제곱) 통계량: {chi2:.2f} | p-value(유의확률): {p_val:.4e}")

# 유의확률(p_val)이 0.01보다 작으면 통계적으로 유의미한 설비 편중이 있다고 판정하는 조건식 작성
if p_val<0.01:# 챔버별 불량률(%) 계산 및 최다 불량 챔버 자동 추출
    fail_rate_by_chamber = (ct_chamber[1] / (ct_chamber[-1] + ct_chamber[1])) * 100
    worst_chamber = fail_rate_by_chamber.idxmax()
    print(f"-> [판정] 특정 챔버에 불량이 통계적으로 유의미하게 집중됨 (p < 0.01)")
    print(f"-> [범위 한정 완료] 핵심 혐의 설비: {worst_chamber} (불량률: {fail_rate_by_chamber[worst_chamber]:.3f}%)")
else:
    print("-> [판정] 모든 챔버의 불량률이 동일함 (설비 간 차이 없음)")
