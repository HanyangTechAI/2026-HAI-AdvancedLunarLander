## env
### render mode
- 기본 null, 비디오 기록시 rgb_array, 직접 눈으로 확인시 human

## paths
### output dir
- 실행 결과물 저장할 폴더 (모델 체크포인트, 플레이데이터, 비디오 등)

### buffer save
- 플레이데이터 기록할 **폴더**
- runner -> buffer save interval 에서 기록 주기 설정 (step 단위)

### video save
- 비디오 기록할 **폴더** (rgb_array 설정 필수)
- runner -> video save episode 에서 기록 주기 설정 (episode 단위)

### agent checkpoint
- 에이전트 학습된 데이터 **불러올** 때 쓸 **파일**

### buffer load
- 플레이데이터 **불러올** 때 쓸 **파일**

## test
- 테스트 모드 활성화 시 사용할 옵션

### render mode
- 위랑 똑같음
- 비디오 기록시 학습때랑 똑같이 하면됨 (rgb_array로)

### episode
- 플레이해볼 에피소드 수

## lightning
### max steps
- 모델이 학습할 스텝수 (3 곱해서 입력 ㄱ)

## checkpoint
- 모델 학습 데이터 저장
- 알아서 읽으면서 ㄱ

