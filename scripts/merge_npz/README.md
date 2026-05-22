# SAC Replay Merge Studio

Local web UI for turning a `Human_Play_Data.zip` archive into one SAC-compatible
replay buffer `.npz`.

## Run

```bash
uv run python scripts/merge_npz/app.py
```

Open the printed local URL, usually:

```text
http://127.0.0.1:8765
```

## Workflow

1. Choose `Human_Play_Data.zip`.
2. Click `Zip 열기`.
3. Filter by player, label, efficiency, step count, or search text.
4. Select the replay files to include.
5. Set an output path, for example `train/total_replay_buffer.npz`.
6. Set `SAC buffer.max_size` to match the training config.
7. Keep `최신 reward function으로 재계산` enabled unless you intentionally want
   to preserve the original rewards.
8. Click `선택 항목 merge 저장`.

The output follows the same merge rule as the root `merge_npz.py`: non-scalar
arrays are concatenated along axis 0, then `ptr`, `max_size`, and `size` are set
for SAC replay loading.

By default, rewards are recomputed before merge. For each selected `.npz`, the
tool reads the matching `.jsonl` inside the zip and applies the current
`advanced_lunar_lander.rewards.compute_lander_reward` function using the selected
reward config's target planet. If a selected replay is missing its matching
`.jsonl`, merge fails rather than silently using stale rewards.

`ptr` is set to the final transition count so new training samples append after
the loaded human data. `max_size` is written from the UI's `SAC buffer.max_size`
field. The tool refuses to merge when selected transitions are greater than or
equal to that max size, because training would otherwise immediately overwrite
loaded replay data or hit an invalid pointer.

The tool also writes a sidecar summary next to the output:

```text
train/total_replay_buffer.npz.summary.json
```
