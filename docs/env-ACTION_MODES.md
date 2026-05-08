# Action Modes

이 문서는 `Advanced Lunar Lander`의 연속형 4차원 액션이 회전 모드에 따라 어떻게 해석되는지 빠르게 설명합니다.

## 공통 액션 벡터

모든 `gymnasium` 환경과 헤드리스 시뮬레이터는 아래 4차원 액션을 사용합니다.

```python
action = [main, lateral, offset, rotation]
```

각 축의 기본 의미:

1. `action[0]`
   메인 추력. 우주선 로컬 `up` 방향으로 힘을 줍니다.
2. `action[1]`
   질량 중심을 지나는 좌우 추력. 회전 없이 측면 이동만 만듭니다.
3. `action[2]`
   `J/L` 채널. 측면 이동과 회전 효과를 동시에 만드는 오프셋 추력 채널입니다.
4. `action[3]`
   회전 채널. 이 축의 정확한 의미는 `rotation_control_mode`에 따라 달라집니다.

## `rotation_control_mode = "constant"`

`action[3]`은 목표 각속도 명령입니다.

- `+1`이면 `+constant_rotation_speed`
- `-1`이면 `-constant_rotation_speed`
- `0`이면 정지 목표

중요한 점:

- 의미는 목표 각속도지만, 실제 각속도는 내부 가감속 한도 안에서 그 목표를 향해 따라갑니다.
- 즉 “순간이동처럼 속도를 딱 고정”하는 모드가 아니라, `0 -> 목표 속도 -> 0`으로 부드럽게 따라가는 형태입니다.

이 모드는 보통 pygame 플레이에서 `--control-scheme qe`를 선택했을 때 사용됩니다.

## `rotation_control_mode = "acceleration"`

`action[3]`은 각가속도 명령입니다.

- `+` 입력은 양의 방향 각속도를 계속 누적
- `-` 입력은 음의 방향 각속도를 계속 누적
- `0`이면 회전 입력 없음

이 모드는 더 물리적인 회전 입력에 가깝고, 에이전트가 회전 관성을 직접 다뤄야 합니다.

## `rotation_control_mode = "jl_constant"`

이 모드는 `JL` 조작 스킴을 위한 런타임 전용 모드입니다.

핵심 특징:

- `action[2]`가 측면 이동과 회전을 동시에 만듭니다.
- `action[3]`은 `constant`와 같은 목표 각속도 의미를 유지합니다.
- 다만 pygame `--control-scheme jl`에서는 사람 입력을 `action[3]`에 연결하지 않습니다.
- 추가로, 공중에서 무입력 상태이면 자동 각속도 감속이 들어갑니다.

즉 RL이나 헤드리스 실험에서는 `action[3]`을 여전히 쓸 수 있지만, 사람 플레이 `JL` 스킴에서는 실질적으로 `W/A/S/D/J/L`만 사용합니다.

## pygame 조작 스킴과의 관계

`--control-scheme qe`

- 키: `W/A/S/D/Q/E`
- 런타임 회전 모드: `constant`
- `Q/E`가 `action[3]`을 제어

`--control-scheme jl`

- 키: `W/A/S/D/J/L`
- 런타임 회전 모드: `jl_constant`
- `J/L`이 `action[2]`를 제어
- `Q/E`는 사람 입력에서 비활성

## RL 실험 시 권장 사항

- 한 학습 run 동안 `rotation_control_mode`는 고정하는 편이 좋습니다.
- `constant`는 조작 의미가 단순해서 초기 학습에 유리합니다.
- `acceleration`은 더 물리적이지만 학습 난도가 더 높습니다.
- `jl_constant`는 사람 플레이에는 편하지만, RL에서는 `action[2]`와 회전이 결합돼 있어 해석이 조금 더 어렵습니다.
