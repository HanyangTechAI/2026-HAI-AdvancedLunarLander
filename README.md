## Advanced Lunar Lander Agent using SAC

### SAC 문서
[한국어](/docs/sac-README.md) | [English](/docs/sac-README_en.md)

### ENV 문서
[한국어](/docs/env-README.md)

#### 플레이하고 기록 만들기 + 기록 재생해보기

먼저 `.env.example`을 참고해서 프로젝트 루트에 `.env` 파일을 만듭니다.

```env
REPLAY_PREFIX=A
```

`REPLAY_PREFIX`는 `A`, `B`, `C` 중 하나만 사용할 수 있습니다.

`outputs/manual_play` 폴더에 리플레이 기록을 저장하면서 플레이하는 명령어:

```bash
uv run -m advanced_lunar_lander play \
  --config configs/env/default_solar_system_random.toml \
  --record-experience outputs/manual_play
```

pygame 창이 닫힌 뒤, 종료 원인이 `stable`이면 터미널에서 이번 에피소드의 효율성을 입력받습니다.
효율성 값은 `1`, `0`, `-1` 중 하나만 입력할 수 있습니다.

종료 원인이 `stable`이 아니면 효율성은 입력받지 않고, 종료 원인만 파일 이름에 들어갑니다.

저장 파일은 포맷별 폴더에 나뉘어 저장됩니다.

```text
outputs/manual_play/
  csv/A15133850_stable_1.csv
  jsonl/A15133850_stable_1.jsonl
  npz/A15133850_stable_1.npz
```

예를 들어 hull contact로 종료되면 효율성 없이 다음처럼 저장됩니다.

```text
outputs/manual_play/npz/A15133850_hull-contact.npz
```

리플레이를 재생해보는 명령어:

```bash
uv run -m advanced_lunar_lander replay \
  --replay outputs/manual_play/npz/A15133850_stable_1.npz
```
