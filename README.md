## Advanced Lunar Lander Agent using SAC

### SAC doc
[Korean](/docs/sac-README.md) | [English](/docs/sac-README_en.md)

### ENV doc
[Korean](/docs/env-README.md)

#### Manual play recording and replay

Create `.env` from `.env.example` and choose the replay prefix.
A is mine. User other please.

```env
REPLAY_PREFIX=A
```

`REPLAY_PREFIX` must be one of `A`, `B`, `C`, `D`, `E` or `F`.

Play while saving replay data under `outputs/manual_play`:

```bash
uv run -m advanced_lunar_lander play --config configs/env/default_solar_system_random.toml --record-experience outputs/manual_play
```

After the pygame window closes, stable episodes ask for an efficiency label. Enter `1`, `0`, or `-1`.

Saved files are split by format:

```text
outputs/manual_play/
  csv/A15133850_stable_1.csv
  jsonl/A15133850_stable_1.jsonl
  npz/A15133850_stable_1.npz
```

If the ending reason is not `stable`, efficiency is not requested and the filename only includes the ending reason:

```text
outputs/manual_play/npz/A15133850_hull-contact.npz
```

Replay a saved buffer:

```bash
uv run -m advanced_lunar_lander replay --replay outputs/manual_play/npz/A15133850_stable_1.npz
```
