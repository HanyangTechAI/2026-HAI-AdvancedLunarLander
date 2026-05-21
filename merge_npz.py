import numpy as np
import glob

npz_files = glob.glob("train/train/drive-download-20260521T162436Z-3-001/*.npz")

# 데이터를 모아둘 빈 딕셔너리 리스트 생성
combined_dict = {}

for i, file_path in enumerate(npz_files):
    with np.load(file_path) as data:
        for key in data.files:
            if key not in combined_dict:
                combined_dict[key] = []
            combined_dict[key].append(data[key])

# 리스트로 모인 배열들을 하나로 축(axis=0) 누적 연산해서 합치기
final_dict = {}
for key, arrays in combined_dict.items():
    final_dict[key] = np.concatenate(arrays, axis=0)

# 합쳐진 거대한 하나의 npz로 저장
np.savez_compressed("train/total_replay_buffer.npz", **final_dict)
print("합치기 완료!")