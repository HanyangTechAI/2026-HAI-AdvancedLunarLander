## Advanced Lunar Lander Agent using SAC

### SAC doc
[🇰🇷 한국어](/docs/sac-README.md) | [🇺🇸 English](/docs/sac-README_en.md)

### ENV doc
[🇰🇷 한국어](/docs/env-README.md)

#### 플레이하고 기록 만들기 + 기록 재생해보기

outputs/manual_play 폴더에 리플레이 기록 저장하면서 플레이하는 명령어
```bash
uv run -m advanced_lunar_lander play \
  --config configs/env/default_solar_system.toml \
  --record-experience outputs/manual_play
```

리플레이를 재생해보는 명령어
```bash
uv run -m advanced_lunar_lander replay \
  --replay outputs/manual_play/2026-05-11_18-03-02/replay_buffer.npz
```
