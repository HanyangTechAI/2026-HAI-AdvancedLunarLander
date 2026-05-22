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
6. Click `선택 항목 merge 저장`.

The output follows the same merge rule as the root `merge_npz.py`: non-scalar
arrays are concatenated along axis 0, then `ptr`, `max_size`, and `size` are set
to the final transition count.

The tool also writes a sidecar summary next to the output:

```text
train/total_replay_buffer.npz.summary.json
```
