# Advanced Lunar Lander

**2026년 1학기 HAI 6조**

Advanced Lunar Lander는 출발 행성에서 이륙해 공전하는 목표 행성에 착륙하는 2D 강화학습 프로젝트입니다. Gymnasium의 Lunar Lander에서 아이디어를 얻어 여러 천체의 중력이 작용하는 시뮬레이터를 만들고, Soft Actor-Critic(SAC)으로 우주선의 추력과 회전을 제어하는 에이전트를 학습했습니다.

최종 발표는 2026년 5월 30일에 진행했습니다. [최종 발표자료 PDF](docs/final-presentation.pdf) · [수동 플레이 영상](https://youtu.be/xni5lI0znU8)

## 프로젝트 결과

- **시뮬레이터와 데이터.** 사람이 직접 플레이하고 에이전트도 학습할 수 있는 공통 환경을 구현했습니다. 팀이 모은 수동 플레이 기록 **371개**를 **428,742개**의 학습 전이로 묶었습니다. 전이 하나에는 우주선의 상태와 조작, 그에 따른 다음 상태와 보상이 담깁니다. 전체 플레이 기록 중 **294개**는 목표 행성에 안정 착륙한 사례입니다. [공개 리플레이 데이터 집계](train/total_replay_buffer_3p.npz.summary.json)
- **에이전트 학습.** 일부 학습 에피소드에서 에이전트가 목표 행성에 닿았습니다. 학습 후반에는 출발 행성 근처에 머무르거나 다시 접촉하는 행동(`source-stuck`)이 반복됐습니다. 이에 상대속도 기반 보상, 이륙 구간 시연을 더 자주 뽑는 샘플링, 항법 관측 항목 보강을 실험했습니다. 프로젝트 종료 시점까지 무작위 행성 배치에서 안정 착륙을 반복할 수 있는 정책은 확보하지 못했습니다.

## 환경과 학습 구성

- **비행 환경.** Box2D로 우주선과 착륙 다리의 물리를 구현하고 Gymnasium에 연결했습니다. 우주선은 비행 중 움직이는 목표를 따라가며, 표면과의 상대속도와 기체 자세를 조절해 안정 착륙 조건을 만족해야 합니다. 시나리오 TOML에서 천체의 중력과 궤도, 초기 배치의 무작위화 여부를 바꿀 수 있습니다. [환경 시나리오](configs/env/)
- **SAC 에이전트.** PyTorch로 두 개의 Q 함수와 엔트로피 온도 자동 조정을 구현했습니다. 팀은 사람의 플레이 기록과 에이전트가 환경에서 수집한 경험을 같은 리플레이 버퍼에 담아 학습하고, 관측값 구성과 보상, 시연 데이터의 사용 비율을 바꿔 가며 실험했습니다. [SAC 소스 코드](src/SAC/)
- **플레이 데이터 도구.** pygame 플레이어에서 상태, 행동, 보상을 저장하고 저장한 비행을 재생할 수 있습니다. 여러 기록을 학습용 버퍼로 합치고, 보상 함수를 수정한 뒤 기존 기록의 보상을 다시 계산하는 도구도 제공합니다. [NPZ 병합 도구](scripts/merge_npz/README.md)

## 실행하기

Python 3.11 이상과 `uv`가 필요합니다. `box2d-py`를 소스에서 빌드할 때는 SWIG와 C++ 빌드 도구가 필요합니다. [uv 설치](https://docs.astral.sh/uv/getting-started/installation/) · [Box2D 빌드 환경](https://github.com/pybox2d/pybox2d/blob/master/INSTALL.md)

```bash
git clone https://github.com/HanyangTechAI/2026-HAI-AdvancedLunarLander.git
cd 2026-HAI-AdvancedLunarLander
uv sync
uv run -m advanced_lunar_lander play --config configs/env/default_solar_system.toml
```

기본 조작에서 `W/S`는 전후 추력, `A/D`는 좌우 추력, `Q/E`는 제자리 회전입니다. 기본 시나리오에서는 목표 행성에 안정적으로 착륙하면 성공하며, 기체 충돌, 다른 행성에 착륙, 비행 영역 이탈, 시간 초과는 실패로 기록합니다. [조작과 액션 공간](docs/env-ACTION_MODES.md)

### SAC 학습

저장소에 포함된 리플레이 버퍼를 불러와 학습합니다. 아래 옵션은 저장된 보상값을 그대로 사용하고 학습 로그를 로컬 CSV로 남깁니다.

```bash
uv run sac-main.py buffer.refresh_rewards_on_train=false +wandb.enable=false
```

시나리오, 관측·행동 차원, 체크포인트 경로 등은 [SAC 학습 설정](configs/sac/advanced_lunar_lander.yaml)에서 확인할 수 있습니다.

<details>
<summary>수동 플레이 기록과 재생</summary>

저장소 루트에 `.env` 파일을 만들고 `REPLAY_PREFIX=A`를 입력합니다. 접두사는 `A`부터 `Z`까지 영문 대문자 한 글자를 사용합니다. [설정 예제](.env.example)

```bash
uv run -m advanced_lunar_lander play --config configs/env/default_solar_system_random.toml --record-experience outputs/manual_play
```

목표 행성에 안정 착륙하면 프로그램이 효율성 라벨 `1`, `0`, `-1`을 묻습니다. 기록은 지정한 폴더의 `csv/`, `jsonl/`, `npz/`에 저장되며, `recording_summary.json`에 종료 유형과 효율성 라벨별 집계가 갱신됩니다.

재생할 때는 `--replay`에 실제로 생성된 NPZ 파일 경로를 지정합니다.

```bash
uv run -m advanced_lunar_lander replay --replay "outputs/manual_play/npz/A15133850_stable_1.npz"
```

</details>

## 더 읽기

- [환경 실행 및 튜닝](docs/env-README.md)
- SAC 구현과 학습 수식 · [한국어](docs/sac-README.md) · [English](docs/sac-README_en.md)
