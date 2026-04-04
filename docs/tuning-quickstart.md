# Tuning Quickstart

이 문서는 팀원이 빠르게 환경 파라미터를 만져보는 용도로만 만든 짧은 안내서입니다.

## 1. 프로젝트 루트 열기

터미널에서 프로젝트 루트 디렉토리로 이동합니다.

```bash
cd /실제경로/2026-HAI-AdvancedLunarLander
```

## 2. 플레이어블 튜닝 화면 실행

아래 명령어를 입력합니다.

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml
```

`Q/E` 스킴으로 돌리고 싶으면:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml --control-scheme qe
```

`J/L` 스킴으로 돌리고 싶으면:

```bash
uv run -m advanced_lunar_lander play --config configs/default_solar_system.toml --control-scheme jl
```

창이 뜨면 전체 태양계 화면, 우주선 확대 화면, 오른쪽 튜닝 패널이 함께 보입니다.

![튜닝 화면 예시](images/tuning-quickstart-updated.png)

## 3. 값 바꾸는 방법

- `T`: 오른쪽 튜닝 패널 켜기/끄기
- `위/아래 방향키`: 바꿀 변수 선택
- `위/아래 방향키 길게 누르기`: 선택이 천천히 가속되며 계속 이동
- `좌/우 방향키`: 현재 선택된 값을 가장 작은 유효 자리부터 조정
- `좌/우 방향키 길게 누르기`: 값이 점점 빨라지며 계속 바뀌고, 키를 떼는 순간 한 번 적용
- `Shift + 좌/우 방향키`: 더 큰 폭으로 더 빠르게 조정
- `R`: 현재 값으로 시뮬레이션 다시 시작
- `F5`: 파일에 저장된 값 다시 불러오기
- `F6`: 지금 화면에서 조정한 값을 현재 TOML 파일에 저장
- 한글 키보드 입력기가 켜져 있어도 같은 키 위치로 조작 가능
- `행성 위치 랜덤 시작`: 리셋할 때 행성 시작 각도를 매번 랜덤으로 바꿀지 선택
- `성공 시 종료`, `시간 초과 시 종료` 같은 토글: 실험 중 종료 조건을 켜고 끌 수 있음
- `QE 회전 입력 방식`: `--control-scheme qe`로 실행했을 때 `상수 각속도`와 `토크`를 바로 바꿔 비교 가능

## 4. 조작하면서 같이 보기

- 왼쪽 HUD: 속도, 가속도, 연료, 회전 상태 확인
- 오른쪽 패널: 어떤 변수를 고르고 있는지 확인
- 우하단 확대 화면: 우주선 움직임과 힘 벡터 확인

## 5. 팀원용 추천 사용법

1. 실행한다.
2. 오른쪽 패널에서 한두 개 변수만 바꿔본다.
3. `R`로 다시 시작해서 느낌을 본다.
4. 괜찮으면 `F6`으로 저장한다.
5. 저장된 `configs/default_solar_system.toml` 값을 팀에 공유한다.

## 6. 자주 만지게 되는 항목

- 각 행성의 `중력 파라미터`
- 각 행성의 `공전 반지름`, `공전 주기`
- 우주선의 `메인 엔진 힘`, `사이드 엔진 힘`
- 우주선의 `오프셋 엔진 힘`, `내부 회전 토크`
- `연료 용량`, `연료 소모율`

## 7. 한 줄 요약

프로젝트 루트에서 `uv run -m advanced_lunar_lander play ...`로 실행한 뒤, `방향키`로 값을 바꾸고 `F6`으로 저장하면 됩니다.
