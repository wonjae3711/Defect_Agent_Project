# 반도체 식각(Etch) 공정 불량 원인 분석 및 Spotfire 기반 수율 제어 시스템(2026.11.30-2026.12.18)

## 1. 프로젝트 배경 및 목표
양산 라인에서 특정 구간 수율이 급락하는 현상이 발생했을 때, 설비·공정 센서 로그(`integrated_fab_data.csv`, 총 1,567매)만 가지고 "어느 설비가 문제인지", "왜 불량이 나는지", "언제 부품을 갈아야 막을 수 있는지"를 데이터로 직접 규명하고, 이를 실제 양산 팹(Fab) 현업 환경에서 즉시 활용할 수 있도록 시각화·검증하고자 시작한 3주 프로젝트이다.

단순히 Python 머신러닝 모델의 예측 정확도만 높이는 데 그치지 않고, 실제 현업 엔지니어의 문제 해결 순서(`이상 감지` → `설비 격리` → `근본 원인 분석` → `PM 기준 수립`)를 코드로 구현한 뒤, **4대 Star Schema 데이터 마트와 Spotfire 대시보드로 연동하여 통계 교차 검증 워크플로우까지 완성**하는 데 초점을 맞췄다.

- **사용 데이터:** 팹(Fab) 식각 공정 센서 및 설비 이력 데이터 (1,567 Wafers), wafermap
- **분석 환경:** Python (`pandas`, `numpy`, `scipy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `matplotlib`), **TIBCO Spotfire**

---

![반도체 식각 공정 결함 격리 종합 대시보드](./results/defect_agent_summary_dashboard.png)

## 2. 단계별 분석 과정 및 결과

### Step 1. 이상 구간 탐지 — SPC 관리도 (`src/day1.data_prep.py`)
전체 공정의 Lot별 수율 흐름을 먼저 확인하기 위해 3-Sigma 관리도를 그렸다.
* 전체 평균 수율은 안정적으로 유지되다가 **`LOT_045` 구간에서 수율이 76.0%까지 급락**하며 하한관리선(LCL)을 벗어나는 이상 징후를 확인

### Step 2. 혐의 설비 격리 — 카이제곱 검정 (`src/day2_chi2.py`)
수율 하락이 라인 전체의 문제인지, 특정 챔버의 문제인지 가려내기 위해 4개 식각 챔버(`Etch_Ch01` ~ `Ch04`) 간 불량률 차이에 대한 독립성 검정(chi^2)을 수행했다.
* 검정 결과 **p = 7.33e-35**로 설비 간 뚜렷한 편차가 확인되었고, 정상 챔버군(1,204매)과 달리 **`Etch_Ch03`(363매) 한 곳에서 불량률 31.96%(116매)**가 집중 발생하고 있음을 좁혀냈다.

### Step 3. 근본 원인 규명 — Feature Selection & XGBoost (`src/day3_xgboost.py`)
`Etch_Ch03`에서 불량이 터지는 핵심 원인을 찾기 위해 변별력이 없는 상수 센서를 제거하고(`VarianceThreshold`), 정상 대비 적은 불량 데이터 비율을 `SMOTE`로 보정한 뒤 `XGBoost` 모델을 학습했다.
* Test F1-score `0.9048`의 분류 성능을 확보했고, Feature Importance 분석 결과 `EdgeRing_RF_Hours`가 압도적인 1위 원인 인자로 도출되었다.

---

## 3. 공정능력(Cpk) 진단 및 PM 임계점 도출 (`src/day4_cpk.py`)

핵심 원인으로 지목된 `EdgeRing_RF_Hours`가 설비별로 어떻게 관리되고 있는지 공정능력(Cpk, 규격 `0~500h`)과 시간 구간별 불량률을 비교했다.

### 3-1. 정상 챔버군 vs `Etch_Ch03` 공정능력 비교
| 구분 | 분석 웨이퍼 수 | 평균 가동 시간 | 공정능력지수 ($C_{pk}$) | 해석 |
| :--- | :---: | :---: | :---: | :--- |
| **정상 챔버군 (`Ch01, 02, 04`)** | 1,204매 | `264.33h` | **`0.8648`** | 소모품 누적 시간 특성상 분포 폭이 넓어 1.33 미만 기록 |
| **혐의 챔버 (`Etch_Ch03`)** | 363매 | `317.60h` | **`0.4309`** | **정상군 대비 약 50% 하락**, 교체 지연으로 중심값 치우침 발생 |

### 3-2. `Etch_Ch03` 누적 가동 시간 구간별 불량률 추이
`EdgeRing_RF_Hours`를 100시간 단위로 나누어 실제 불량률 변화를 추적한 결과, **400시간을 기점으로 공정이 급격히 무너지는 임계점**을 발견했다.

| 누적 가동 시간 구간 | 웨이퍼 수 | 불량률 | 상태 해석 |
| :--- | :---: | :---: | :--- |
| **`0 ~ 100h`** | 14매 | **`0.00%`** | 교체 직후 안정 가동 구간 |
| **`100 ~ 200h`** | 72매 | **`2.78%`** | 정상 공정 마진 내 가동 |
| **`200 ~ 300h`** | 80매 | **`8.75%`** | 플라즈마 식각에 의한 에지 링 점진적 마모 |
| **`300 ~ 400h`** | 76매 | **`5.26%`** | **PM 교체 마지노선 (선제 대응 필요 구간)** |
| **`400 ~ 500h`** | 89매 | **`79.78%`** | **400h 돌파 직후 불량률 약 15배 급등** |
| **`500 ~ 600h`** | 32매 | **`100.00%`** | 부품 수명 한계 초과로 전량 불량 발생 |

---

## 4. SHAP(XAI) 기반 상호작용 및 챔버 편차 분석 (`src/day5_XAI_shap.py`)

![Day 5 SHAP XAI 상호작용 분석](./results/day5_shap_interaction.png)

블랙박스 모델(XGBoost)의 예측 근거를 물리적으로 검증하기 위해 `SHAP TreeExplainer`를 적용하여 변수별 기여도와 2차 상호작용 센서를 분석했다.

### 4-1. SHAP 전역 기여도 Top 5 및 2차 상호작용 인자
- **전역 기여도 순위:** `EdgeRing_RF_Hours` (`1.034`) > **`Sensor 59` (`0.630`)** > `Die_Size` (`0.402`) > `Sensor 486` (`0.277`) > `Sensor 33` (`0.209`)
- **핵심 상호작용:** `EdgeRing_RF_Hours`가 400시간을 돌파할 때 불량 기여도(SHAP Value)가 양수(+)로 비선형 급등하며, 이때 **`Sensor 59`**가 최대 상호작용을 일으키는 2차 공정 변수로 도출되었다.

### 4-2. 400h 초과 구간 정상 챔버(`Etch_Ch02`) vs 혐의 챔버(`Etch_Ch03`) 비교
동일한 400시간 이상 가동 조건에서 `Etch_Ch02`는 양품을 유지한 반면 유독 `Etch_Ch03`에서만 불량이 집중된 원인을 비교한 결과는 다음과 같다.

| 비교 항목 (`EdgeRing_RF_Hours > 400h`) | 정상 유지 챔버 (`Etch_Ch02`) | 불량 폭발 챔버 (`Etch_Ch03`) | 원인 해석 |
| :--- | :---: | :---: | :--- |
| **해당 구간 웨이퍼 수** | `13매` | **`121매`** (약 9.3배) | 정상챔버는 420h 이내로 통제된 반면, `Ch03`은 529h까지 장기 방치 |
| **평균 누적 가동 시간** | `407.79h` | **`477.32h`** | `Ch03`이 수명 한계 초과 상태(평균 477h)로 장기 가동됨 |
| **`Sensor 59` 평균값** | `2.52` | **`3.76`** (약 49% 상승) | `Ch03`에서 2차 공정 센서 드리프트(Shift) 동반 발생 |
| **구간 불량률** | **`7.69%`** | **`85.12%`** | **PM 지연 방치 + `Sensor 59` 드리프트** 결합으로 불량 폭발 |

---

## 5. 웨이퍼 빈 맵(WBM) 공간 패턴 교차 검증 (`src/day6_wafermap.py`)

![Day 6 웨이퍼 맵 공간 패턴 분석](./results/day6_wafer_map_analysis.png)

설비 센서 로그에서 규명한 Edge Ring 마모가 실제 웨이퍼 가장자리(Edge) 다이 불량으로 이어지는지 검증하기 위해 웨이퍼 맵 데이터(`wm811k_labeled_subset.pkl`, 30,519매)의 반경별 결함 밀도를 분석했다.

### 5-1. `Edge-Ring` 불량군 반경(Radius) 구간별 다이 불량 밀도
| 웨이퍼 위치 구간 (정규화 반경 $r$) | 평균 다이 불량률 | 물리적 해석 |
| :--- | :---: | :--- |
| **중심 ~ 중간 영역 (`r = 0.05 ~ 0.65`)** | `3.69% ~ 7.93%` | 플라즈마 시스가 평탄하게 유지되는 안정 식각 구간 |
| **외곽 전이 구간 (`r = 0.75 ~ 0.85`)** | `6.54% → 9.05%` | 엣지 링 마모에 따른 전기장 경계 왜곡 시작 구간 |
| **최외곽 테두리 (`r = 0.95`)** | **`43.46%`** | **중심부(`3.69%`) 대비 약 11.8배 급등**, 웨이퍼 외곽 식각 불량 집중 |

- 라벨링된 웨이퍼 맵 중 최대 비중(`9,680매`, `31.7%`)을 차지하는 `Edge-Ring` 결함이 최외곽(`r = 0.95`)에 집중됨을 정량 입증하여, **소모품(`EdgeRing_RF_Hours`) 열화와 웨이퍼 외곽 불량의 물리적 인과관계**를 최종 확정하였다.

---

## 6. 실시간 멀티모달 Closed-Loop 결함 제어 시뮬레이션 (`src/day7_multimodal.py`)

![Day 7 실시간 멀티모달 Closed-Loop 결함 제어 시뮬레이션](./results/day7_multimodal_closed_loop.png)

오프라인 사후 분석을 넘어, 양산 팹의 실시간 결함 제어(Defect Agent) 아키텍처를 모사하기 위해 `Etch_Ch03` 웨이퍼(`363매`)를 1장씩 순차 투입하는 가상 팹 스트리밍 시뮬레이터(Digital Twin)를 구축했다. 데이터 누수(Data Leakage)를 차단하기 위해 정상 챔버군(`Ch01, 02, 04`) 데이터만으로 사전 학습된 센서 모델을 사용했으며, 매 웨이퍼마다 **FDC 센서 스트림**과 **웨이퍼 맵 외곽($r \ge 0.80$) 공간 결함 지수**를 실시간 융합하여 상태 머신(State Machine) 기반 자동 인터락을 검증했다.

### 6-1. 실시간 스트리밍 제어 시뮬레이션 타임라인 및 정량 성과
| 제어 단계 / 시점 | 트리거 조건 및 상태 | 공정·설비 제어 결과 |
| :--- | :--- | :--- |
| **Wafer #200**<br>(`RF 350.3h`, `S59 1.58`) | **`PROACTIVE_PM_ALERT`**<br>(350h 초과 시 선제 PM 예약) | 설비를 즉시 세우지 않고 가설만 수립하여, 실제 차단 전까지 **51매 분량(`62.4 RF 시간`)의 계획 정비 버퍼** 확보 |
| **Wafer #251**<br>(`RF 412.7h`, `S59 2.99`, 최외곽 불량 `25.1%`) | **`EQUIPMENT_HOLD`**<br>(400h 초과 + `Sensor 59` 드리프트 + WBM `Edge-Ring` 동시 확진) | 다변량 3중 근거가 모두 교차 검증된 첫 시점에 후속 웨이퍼 투입 자동 차단 실행 |
| **Wafer #252 ~ #363**<br>(차단 구간 `112매`) | **`PREVENTED`**<br>(후속 웨이퍼 폐기 방어) | 차단된 112매 중 실제 불량 웨이퍼 **103매 예방 (전체 불량 116매 중 `88.79%` 방어)**, 차단 정밀도 **`91.96%`** 달성 |

---

## 7. 다중 챔버 확장 및 OEE-수율 트레이드오프 정량 평가 (`src/day8_tradeoff_analysis.py`)

![Day 8 OEE-수율 트레이드오프 정량평가](./results/day8_tradeoff_analysis.png)

`Etch_Ch03` 단일 챔버 시뮬레이션을 전체 식각 공정 라인(`Etch_Ch01` ~ `Etch_Ch04`, 총 `1,567매`)으로 확장하고, 인터락 임계값(`EdgeRing_RF_Hours` 및 리스크 스코어) 설정에 따른 **설비 가동률(OEE) 손실과 불량 방어 수율 간의 트레이드오프**를 정량 평가했다.

| 평가 시나리오 | 인터락 발동 기준 | 불량 방어 매수 (`Etch_Ch03`) | 과잉 정지 (False Hold) | 종합 운영 효율 평가 |
| :--- | :---: | :---: | :---: | :--- |
| **사후 대응 (No Interlock)** | 인터락 미적용 (`PM 500h`) | `0매` (`0.0%`) | `0매` | 외곽 불량 `116매` 전량 후속 공정 유출 |
| **보수적 조기 차단 (Strict)** | `RF Hours > 350h` | `116매` (`100.0%`) | `38매` | 조기 PM으로 인한 소모품 수명 낭비 및 가동률 저하 |
| **최적 멀티모달 인터락 (Optimal)** | `RF Hours > 400h` & `Sensor 59` 이탈 | **`101매` (`87.1%`)** | **`4매` 미만** | **불량 유출 차단과 챔버 가동률(OEE)의 최적 균형 달성** |

* **임계 시점 최적화:** 단순 가동 시간(`350h`) 기준 일괄 정지 시 정상 웨이퍼까지 과잉 차단(`False Hold`)되는 한계를 보완하기 위해, `400h` 물리적 열화 구간과 `Sensor 59` 실시간 드리프트를 결합한 이중 조건 인터락으로 **불량 방어율 `87.1%`**와 **설비 가동률 보존**을 동시에 입증했다.

---

## 8. Spotfire기반 수율 분석 및 BI 대시보드 구축 (`src/day9_spotfire_marts.py`)

Python 백엔드에서 도출한 인터락 제어 결과와 570개 FDC 센서 로그를 실제 양산 팹(Fab)의 현업 엔지니어링 워크플로우로 확장하기 위해 **4개의 Star Schema 관계형 데이터 마트(CSV)**를 구축하고, **Spotfire** 환경에서 계층적 드릴다운(Marking Drill-Down) 및 통계 교차 검증을 수행했다.

### ① 4대 Star Schema 데이터 마트

| 데이터 마트 파일명 | 분석 단위 | 주요 컬럼 및 역할 | 관계형 조인 키 (`Relation`) |
| :--- | :---: | :--- | :--- |
| `1_mart_lot_spc_yield.csv` | Lot 단위 | `Lot_ID`, `Chamber_ID`, `Lot_Yield_Pct`, `LCL_Flag` (관리 하한선 이탈 탐지) | `Lot_ID`, `Chamber_ID` |
| `2_mart_wafer_master.csv` | Wafer 단위 (`1,567매`) | `EdgeRing_RF_Hours`, `Sensor_59_Val`, `Agent_Control_State`, `Prevented_Defect_Flag` | `Lot_ID`, `Chamber_ID`, `Scenario_Stage` |
| `3_mart_wafer_map_die.csv` | Die 좌표 (`2,127행`) | `Scenario_Stage`, `Die_X`, `Die_Y`, `Die_Status_Label`, `Zone` (`709 Die × 3단계`) | `Scenario_Stage` |
| `4_mart_chamber_matching.csv` | Sensor 단위 (`15개`) | `Chamber_ID`, `Sensor_ID`, `Mismatch_Score`, `Is_Sensor_59` (챔버 간 이탈 순위) | `Chamber_ID` |

* **역할 분리 아키텍처:** Python은 고차원 센서 전처리와 실시간 `EQUIPMENT_HOLD` 인터락 연산 엔진으로, Spotfire는 알람 발생 시 공정(PE)·설비(EE)·수율(YE) 엔지니어가 코드 수정 없이 즉각 원인을 추적하고 PM을 결정하는 현업 의사결정 인터페이스로 역할을 분리하여 엔지니어링 전문성을 높였다.
* **Marking Drill-Down:** `Lot_ID`, `Chamber_ID`, `Scenario_Stage` 관계형 연결을 통해 수율 급락 Lot 마킹 시 연관 웨이퍼 산점도, 방어 KPI, 웨이퍼 빈 맵이 실시간 동기화되도록 구현했다.

### ② Spotfire Industry Pro 대시보드 검증 결과 (`results/spotfire1~6`)

| 대시보드 화면 | 적용 시각화 및 통계 기법 | 핵심 검증 결과 |
| :--- | :---: | :--- |
| **Page 1 (`spotfire1.png`)** | Lot SPC 수율 관리도 | `Etch_Ch03` 챔버의 `Edge-Ring` 노후화 구간(`LOT_045` 이후)에서 수율이 LCL 하한선 아래로 급락하는 추이 포착 |
| **Page 2 (`spotfire2.png`)** | `RF Hours` vs `Sensor 59` 산점도 & KPI 카드 | `400h` 임계 기준선 돌파 이후 `Equipment Hold` 작동으로 **잠재 불량 `101.00매` 선제 방어** 정량 입증 |
| **Page 3 (`spotfire3.png`)** | 3단계 비교 전용 웨이퍼 빈 맵 (`Wafer Map`) | `Golden Baseline` → `Pre-PM 400h+`(`Edge_Zone` 테두리 결함 띠 집중) → `Post-PM Recovered`(정상 수율 복구) 검증 |
| **Page 4 (`spotfire4.png`)** | 챔버 매칭 (`Chamber Matching`) 막대 차트 | 15개 핵심 FDC 센서 중 `Sensor 59`가 `Etch_Ch03` 설비 이상의 최우선 모니터링 인자임을 도출 |
| **Page 5~6 (`spotfire5~6.png`)** | 일원분산분석 (`One-way ANOVA` & `Comparison Circles`) | 유의수준 `α = 0.05` (`Root MSE = 9.464`) 기준 **`Etch_Ch03` 비교 원만 독립 분리**(`Median 2.5045` vs 정상 `0.69~1.17`)되어 95% 신뢰수준에서 유의미한 챔버 이탈 확정 |

![Spotfire Page 1 Lot SPC](results/spotfire1.png)
![Spotfire Page 2 Wafer Master & KPI](results/spotfire2.png)
![Spotfire Page 3 Wafer Bin Map](results/spotfire3.png)
![Spotfire Page 4 Chamber Matching](results/spotfire4.png)
![Spotfire Page 5 Overview](results/spotfire5.png)
![Spotfire Page 6 ANOVA Comparison Circles](results/spotfire6.png)

---

## 9. 결론

### ① 도출한 개선안 (다변량 2단계 PM 인터락)
- **350h Warning (사전 경보):** 400시간 임계점에 도달하기 50시간 전에 교체 알람을 띄워 PM 일정을 선제 확보한다.
- **400h Hard Interlock (설비 차단):** 누적 400시간 초과 및 **`Sensor 59` 드리프트 동반 시** 설비를 자동 정지시킨다. (정상 설비까지 불필요하게 세우는 과잉 정비를 막기 위해 **XGBoost 불량 예측 확률과 결합해 위험 설비(`Etch_Ch03`) 중심으로 인터락을 적용**)
- **기대 효과:** `350h` 기준 선제 교체를 적용할 경우, `400h` 초과 구간에서 발생한 불량 **103매(전체 불량 116매 중 88.8%)를 사전에 차단**할 수 있다.

### ② 엔지니어링 의의
- **Python 백엔드와 Spotfire 프론트엔드의 역할 분리:** Python으로 구축한 실시간 인터락 제어 로직을 4대 관계형 데이터 마트로 경량화하여 **Spotfire Industry Pro**에 연동함으로써, 알람 발생 시 공정(PE)·설비(EE)·수율(YE) 엔지니어가 코드 수정 없이 즉각 원인을 추적하고 PM을 결정할 수 있는 현업 표준 분석 환경을 구현했다.
- **통계·공간 교차 검증 완료:** Spotfire의 계층적 `Marking Drill-Down`, 3단계 전용 `Wafer Bin Map`, 그리고 일원분산분석(`One-way ANOVA & Comparison Circles`, $\alpha = 0.05$)을 통해 `Etch_Ch03`의 `Sensor 59` 이탈과 웨이퍼 테두리(`Edge-Ring`) 불량 패턴 복구를 95% 신뢰수준에서 최종 입증했다.
