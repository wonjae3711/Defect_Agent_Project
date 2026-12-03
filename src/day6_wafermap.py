import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 한글 폰트 및 마이너스 기호 깨짐 방지
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 1. 경로 설정 및 웨이퍼 맵(.pkl) 데이터 로드
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)

pkl_candidates = [
    os.path.join(data_dir, "wm811k_labeled_subset.pkl"),
    os.path.join(data_dir, "LSWMD.pkl")
]
pkl_path = next((p for p in pkl_candidates if os.path.exists(p)), None)
if pkl_path is None:
    found = glob.glob(os.path.join(data_dir, "*.pkl"))
    if not found:
        raise FileNotFoundError
    pkl_path = found[0]
print(f"로드된 웨이퍼 맵 파일: {os.path.basename(pkl_path)}")
df_wm = pd.read_pickle(pkl_path)

# 라벨 문자열 정리 (WM-811K 포맷 대응)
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
print("\n웨이퍼 맵 결함 패턴(failureType) 분포")
print(df_wm['clean_label'].value_counts())

# 2. 반경 거리(Normalized Radius)별 불량 밀도 계산 함수
def compute_radial_profile(wafer_maps, bins=10):
    bin_edges = np.linspace(0, 1.0, bins + 1)
    defect_counts = np.zeros(bins)
    total_die_counts = np.zeros(bins)

    for wmap in wafer_maps:
        wmap = np.array(wmap)
        if wmap.ndim != 2:
            continue
        h, w = wmap.shape
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        max_r = max(cy, cx)
        if max_r == 0:
            continue

        y_idx, x_idx = np.indices((h, w))
        r_norm = np.sqrt(((y_idx - cy) / max_r) ** 2 + ((x_idx - cx) / max_r) ** 2)

        # WM-811K 규칙: 0 = 웨이퍼 외부, 1 = 양품(Pass), 2 = 불량(Fail)
        valid_mask = (wmap == 1) | (wmap == 2)
        defect_mask = (wmap == 2)

        r_valid = r_norm[valid_mask]
        d_valid = defect_mask[valid_mask]

        for b in range(bins):
            in_bin = (r_valid >= bin_edges[b]) & (r_valid < bin_edges[b + 1])
            total_die_counts[b] += np.sum(in_bin)
            defect_counts[b] += np.sum(d_valid[in_bin])

    rates = np.divide(defect_counts, total_die_counts, out=np.zeros_like(defect_counts), where=total_die_counts > 0)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    return bin_centers, rates * 100.0

# Edge-Ring vs 정상(none) 그룹 분리
edge_df = df_wm[df_wm['clean_label'].str.lower() == 'edge-ring']
none_df = df_wm[df_wm['clean_label'].str.lower() == 'none']

if len(edge_df) == 0:
    raise ValueError("데이터셋에 'Edge-Ring' 라벨이 없습니다. 출력된 clean_label 목록을 확인해 주세요.")

r_centers, edge_radial_rates = compute_radial_profile(edge_df[map_col].tolist(), bins=10)
_, none_radial_rates = compute_radial_profile(none_df[map_col].head(300).tolist(), bins=10) if len(none_df) > 0 else (r_centers, np.zeros_like(r_centers))

print("\n[Edge-Ring 불량군] 웨이퍼 중심→외곽(Radius) 구간별 불량 밀도(%)")
for r_c, rate in zip(r_centers, edge_radial_rates):
    print(f"정규화 반경 r = {r_c:.2f} : 평균 다이 불량률 {rate:.2f}%")

# 3. 평균 웨이퍼 맵(Stacked Heatmap) 생성 (크기 정규화 리샘플링)
def resize_nearest(wmap, target_size=(32, 32)):
    wmap = np.array(wmap)
    h, w = wmap.shape
    row_idx = (np.linspace(0, h - 1, target_size[0])).astype(int)
    col_idx = (np.linspace(0, w - 1, target_size[1])).astype(int)
    return wmap[np.ix_(row_idx, col_idx)]

stacked_defects = []
for wmap in edge_df[map_col].head(200):
    resized = resize_nearest(wmap, (32, 32))
    stacked_defects.append((resized == 2).astype(float))
mean_edge_heatmap = np.mean(stacked_defects, axis=0) * 100.0

# 4. 공간 패턴 분석 대시보드 시각화
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=300)
fig.suptitle('공간 패턴 검증: Edge-Ring 불량 웨이퍼 맵 및 반경별 결함 밀도 분석',
             fontsize=14, fontweight='bold', y=0.98)

# 패널 1: 대표 Edge-Ring 불량 웨이퍼 원본 샘플
ax1 = axes[0]
sample_map = np.array(edge_df[map_col].iloc[0])
im1 = ax1.imshow(sample_map, cmap='viridis', interpolation='nearest')
ax1.set_title('대표 Edge-Ring 불량 웨이퍼 샘플\n(0:외부 / 1:양품 / 2:불량)', fontsize=11, fontweight='bold')
ax1.axis('off')
plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

# 패널 2: Edge-Ring 불량 웨이퍼 누적 평균 히트맵
ax2 = axes[1]
im2 = ax2.imshow(mean_edge_heatmap, cmap='hot', interpolation='bilinear')
ax2.set_title(f'Edge-Ring 불량 누적 평균 히트맵\n(n={len(stacked_defects)}매 겹침, 외곽 고리 집중 확인)', fontsize=11, fontweight='bold')
ax2.axis('off')
cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
cbar2.set_label('다이 불량 빈도 (%)', fontsize=9.5)

# 패널 3: 중심(r=0) -> 외곽(r=1.0) 반경별 불량률 프로파일
ax3 = axes[2]
ax3.plot(r_centers, edge_radial_rates, marker='o', color='#D9534F', linewidth=2.5, label='Edge-Ring 불량군')
if len(none_df) > 0:
    ax3.plot(r_centers, none_radial_rates, marker='s', color='#5B9BD5', linestyle='--', linewidth=2.0, label='정상(none) 웨이퍼군')

ax3.axvspan(0.75, 1.0, color='#D9534F', alpha=0.12, label='웨이퍼 외곽(Edge) 영역')
ax3.set_title('반경(Radius) 위치별 평균 다이 불량률', fontsize=11, fontweight='bold')
ax3.set_xlabel('정규화 반경 (0.0=중심 ~ 1.0=최외곽)', fontsize=10.5)
ax3.set_ylabel('다이 불량률 (%)', fontsize=10.5)
ax3.grid(True, linestyle=':', alpha=0.6)
ax3.legend(loc='upper left', fontsize=9)

plt.tight_layout(rect=[0, 0.02, 1, 0.92])
out_path = os.path.join(results_dir, "day6_wafer_map_analysis.png")
plt.savefig(out_path, dpi=300)
plt.close()

print(f"\n웨이퍼 맵 분석 시각화 저장 완료: {out_path}")
