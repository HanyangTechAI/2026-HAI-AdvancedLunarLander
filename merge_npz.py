import numpy as np
import glob
import os

# 1. 파일 목록 가져오기
npz_files = glob.glob("train/drive-download-20260521T164501Z-3-001/*.npz")
npz_files.sort()

if not npz_files:
    print("❌ .npz 파일을 찾을 수 없습니다.")
    exit()

combined_dict = {}
print(f"🚀 총 {len(npz_files)}개의 npz 파일 분석 및 병합 시작...")

# 2. 궤적 데이터(states, actions 등)만 먼저 모으기
for file_path in npz_files:
    with np.load(file_path) as data:
        for key in data.files:
            # 스칼라 값들은 우선 패스 (나중에 따로 처리)
            if data[key].shape == ():
                continue
                
            if key not in combined_dict:
                combined_dict[key] = []
            combined_dict[key].append(data[key])

# 3. 배열들 합치기
final_dict = {}
for key, arrays in combined_dict.items():
    final_dict[key] = np.concatenate(arrays, axis=0)
    print(f"🔑 테이블 명: {key:<12} | 📊 합쳐진 크기(Shape): {final_dict[key].shape}")

# 4. 🔥 [핵심 추가] 에러 해결을 위한 ptr 및 max_size 계산 및 주입
# 합쳐진 전체 데이터의 총 행 수 (예: 13940)
total_samples = final_dict['states'].shape[0]

# 학습 코드(buffer.py)가 에러 없이 작동하도록 형식 스칼라(0차원 배열)로 생성
final_dict['ptr'] = np.array(total_samples, dtype=np.int64)      # 현재 버퍼가 다 채워졌으므로 포인터는 끝을 가리키게 함
final_dict['max_size'] = np.array(total_samples, dtype=np.int64) # 최대 사이즈도 현재 총 데이터 양만큼으로 설정
final_dict['size'] = np.array(total_samples, dtype=np.int64)     # 현재 들어있는 데이터 수

print(f"\n🛠️ 에러 방지용 스칼라 데이터 추가 완료:")
print(f"   - ptr: {total_samples}")
print(f"   - max_size: {total_samples}")

# 5. 하나의 거대한 npz 파일로 압축 저장
output_path = "train/total_replay_buffer.npz"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
np.savez_compressed(output_path, **final_dict)

print(f"\n✨ [병합 완료] '{output_path}'에 정상 저장되었습니다! 다시 sac-main.py를 실행해 보세요.")