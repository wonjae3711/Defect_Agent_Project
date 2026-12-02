import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, f1_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "integrated_fab_data.csv")
df = pd.read_csv(data_path)

df_ch03 = df[df['Chamber_ID']== 'Etch_Ch03'].copy()

# 1. 리스트로 뽑기
exclude_cols = ['Wafer_ID', 'Lot_ID', 'Chamber_ID', 'Pass/Fail', 'Timestamp', 'is_pass']
# 숫자형(float, int) 컬럼만 자동으로 선택하되, 타겟 컬럼('Pass/Fail', 'is_pass')은 제외!
sensor_cols = [col for col in df_ch03.select_dtypes(include='number').columns if col not in ['Pass/Fail', 'is_pass']]
X = df_ch03[sensor_cols]

# 2. 불량(Pass/Fail == 1)이면 1, 아니면 0이 되도록 정답(y) 만들기
y = (df_ch03['Pass/Fail'] == 1).astype(int)

# 3. X와 y를 8:2(test_size=0.2)로 나누기 (random_state=42, stratify=y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y
)

# 분산 0.0인 상수 센서 제거 & SMOTE 데이터 불균형 보정

# 1. 분산이 0.0인 상수 센서 제거 도구 생성
selector = VarianceThreshold(threshold=0.0)

X_train_var = selector.fit_transform(X_train)
X_test_var = selector.transform(X_test)
selected_sensors = X.columns[selector.get_support()]

# 2. SMOTE로 학습 데이터(X_train_var, y_train)의 정상:불량 비율 1:1 맞추기
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_var, y_train)

# XGBoost 모델 학습 및 핵심 원인 센서 Top 5 추출

# 1. XGBoost 분류기 생성 후 SMOTE 학습 데이터로 학습시키기
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)
model.fit(X_train_smote, y_train_smote)

# 2. 변수 중요도(feature_importances_)에 센서 이름표를 붙여 내림차순(False) 정렬 후 Top 5 추출
importances = pd.Series(model.feature_importances_, index=selected_sensors)
top5_sensors = importances.sort_values(ascending=False).head(5)

# ------------------------------------------------------------------------------
# [결과 출력] Step 3 변경점 조사 및 근본 원인 센서 Top 5 리포트
# ------------------------------------------------------------------------------
print("Etch_Ch03 데이터 전처리 및 불균형 보정 요약 ")
print(f"분석 대상 웨이퍼: {len(df_ch03)}장 (Train: {len(X_train)}장 / Test: {len(X_test)}장)")
print(f"유효 센서 필터링: {len(sensor_cols)}개 -> {len(selected_sensors)}개 (분산 0 상수 센서 제거)")
print(f"SMOTE 적용 후 Train 분포: 정상(0) {(y_train_smote == 0).sum()}장 vs 불량(1) {(y_train_smote == 1).sum()}장")

print("\n Etch_Ch03 불량 유발 핵심 원인 센서 Top 5 ")
for rank, (sensor_name, score) in enumerate(top5_sensors.items(), start=1):
    normal_mean = df_ch03[df_ch03['Pass/Fail'] == -1][sensor_name].mean()
    defect_mean = df_ch03[df_ch03['Pass/Fail'] == 1][sensor_name].mean()
    print(f"{rank}위: {sensor_name:<12} | 중요도(Gain): {score:.4f} | 정상 평균: {normal_mean:.4f} -> 불량 평균: {defect_mean:.4f}")


#아껴둔 Test 데이터(X_test_var, y_test)로 모델 예측 성능 검증
# 1. 한 번도 본 적 없는 Test 데이터(X_test_var)로 정상(0)/불량(1) 예측하기
y_pred = model.predict(X_test_var)

# 2. 실제 정답(y_test)과 모델 예측(y_pred)을 비교하여 정확도 & F1-score 계산
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\n XGBoost 모델 실전 검증 결과 (Test 73장) ")
print(f"정확도 (Accuracy) : {acc * 100:.2f}%")
print(f"F1-score (불량 탐지): {f1:.4f}")





