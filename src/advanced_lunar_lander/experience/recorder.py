from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import csv
import json
import numpy as np
import time


@dataclass
class StepInfoRecord:
    episode: int
    step: int
    reward: float
    terminated: bool
    truncated: bool
    done: bool
    action: object
    info: object
    frame_path: str = None


class ExperienceRecorder:
    def __init__(
        self,
        buffer,
        save_dir=None,
        save_info=True,
        save_frames=False,
        frame_stride=1,
    ):
        self.buffer = buffer
        self.save_root = Path(save_dir) if save_dir is not None else None
        self.save_dir = None
        self.save_info = save_info
        self.save_frames = save_frames
        self.frame_stride = max(1, int(frame_stride))

        self.current_state = None
        self.episode = -1
        self.step = 0
        self.records = []

        self.frame_dir = None

    def reset(self, initial_state, info=None):
        self.current_state = np.asarray(initial_state, dtype=np.float32)
        self.episode += 1
        self.step = 0
        if self.save_info and info is not None:
            self.records.append(
                StepInfoRecord(
                    episode=self.episode,
                    step=-1,
                    reward=0.0,
                    terminated=False,
                    truncated=False,
                    done=False,
                    action=None,
                    info={"reset": info},
                )
            )

    def record_step(self, action, next_state, reward, terminated, truncated, info=None, frame=None):
        if self.current_state is None:
            raise RuntimeError("ExperienceRecorder.reset() must be called before record_step().")

        action_array = np.asarray(action, dtype=np.float32)
        next_state_array = np.asarray(next_state, dtype=np.float32)
        done = bool(terminated or truncated)

        self.buffer.add(self.current_state, action_array, reward, next_state_array, done)

        frame_path = self._save_frame(frame) if frame is not None else None
        if self.save_info:
            self.records.append(
                StepInfoRecord(
                    episode=self.episode,
                    step=self.step,
                    reward=float(reward),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    done=done,
                    action=_to_jsonable(action_array),
                    info=_to_jsonable(info or {}),
                    frame_path=str(frame_path) if frame_path is not None else None,
                )
            )

        self.current_state = next_state_array
        self.step += 1

    def save(self, save_dir=None, efficiency=None):
        output_root = Path(save_dir) if save_dir is not None else self.save_root
        if output_root is None:
            raise ValueError("No save directory configured. Pass `save_dir` to save().")

        label = self.end_label()
        filename = _recording_stem(label, efficiency)
        paths = {}

        paths["buffer"] = self.buffer.save(output_root / "npz" / f"{filename}.npz")

        if self.save_info:
            info_path = output_root / "jsonl" / f"{filename}.jsonl"
            info_path.parent.mkdir(parents=True, exist_ok=True)
            with info_path.open("w", encoding="utf-8") as handle:
                for record in self.records:
                    handle.write(json.dumps(_to_jsonable(asdict(record)), ensure_ascii=False) + "\n")
            paths["infos"] = info_path

            csv_path = output_root / "csv" / f"{filename}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                fieldnames = ["episode", "step", "reward", "terminated", "truncated", "done", "action", "info", "frame_path"]
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for record in self.records:
                    row = _to_jsonable(asdict(record))
                    row["action"] = json.dumps(row["action"], ensure_ascii=False)
                    row["info"] = json.dumps(row["info"], ensure_ascii=False)
                    writer.writerow(row)
            paths["infos_csv"] = csv_path

        paths["summary"] = _update_recording_summary(output_root)

        return paths

    def _save_frame(self, frame):
        if not self.save_frames or self.frame_dir is None:
            if not self.save_frames or self.save_root is None:
                return None
            if self.save_dir is None:
                self.save_dir = _session_dir(self.save_root, "recording")
            self.frame_dir = self.save_dir / "frames"
            self.frame_dir.mkdir(parents=True, exist_ok=True)
        if self.frame_dir is None:
            return None
        if self.step % self.frame_stride != 0:
            return None

        path_base = self.frame_dir / f"episode_{self.episode:04d}_step_{self.step:06d}"

        if hasattr(frame, "get_width") and hasattr(frame, "get_height"):
            path = path_base.with_suffix(".png")
            import pygame

            pygame.image.save(frame, path)
            return path

        path = path_base.with_suffix(".npy")
        np.save(path, np.asarray(frame))
        return path

    def end_label(self):
        for record in reversed(self.records):
            info = record.info

            if not isinstance(info, dict):
                continue

            if "reset" in info:
                continue

            status = str(info.get("status", "") or "").lower()
            reason = str(info.get("reason", "") or "").lower()

            text = f"{status} {reason}"

            if "wrong" in text or "non-target" in text:
                return "wrong_body"

            if "stable" in text or "landed" in text or "success" in text:
                return "stable"

            if "hull" in text or "contact" in text or "crash" in text or "collision" in text:
                return "hull_contact"

            if "timeout" in text or "time_limit" in text or "max_step" in text:
                return "timeout"

            if "escape" in text or "escaped" in text or "out_of_bounds" in text:
                return "escaped"

            if "fuel" in text:
                return "fuel_empty"

            if "manual" in text or "quit" in text or "esc" in text:
                return "manual_exit"

            if reason:
                return reason

            if status:
                return status

        return "recording"


def _to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _session_dir(save_dir, label="recording"):
    save_dir = Path(save_dir)
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    name = f"{timestamp}({_safe_label(label)})"
    path = save_dir / name
    suffix = 1
    while path.exists():
        path = save_dir / f"{name}_{suffix:02d}"
        suffix += 1
    return path


def _safe_label(label):
    text = str(label or "recording")
    safe = []
    for char in text:
        if char.isalnum() or char in {"-", "_"}:
            safe.append(char)
        elif char.isspace():
            safe.append("_")
    return "".join(safe).strip("_")[:80] or "recording"


def _recording_stem(label, efficiency=None):
    prefix = _load_replay_prefix()
    timestamp = time.strftime("%d%H%M%S")
    safe_label = _safe_label(label).replace("_", "-")
    parts = [f"{prefix}{timestamp}", safe_label]
    if efficiency is not None:
        parts.append(str(efficiency))
    return "_".join(parts)


def _update_recording_summary(save_dir):
    save_dir = Path(save_dir)
    label_counts = Counter()
    stable_efficiency_counts = Counter({"1": 0, "0": 0, "-1": 0})

    npz_dir = save_dir / "npz"
    npz_paths = sorted(npz_dir.glob("*.npz")) if npz_dir.exists() else []
    for path in npz_paths:
        label, efficiency = _recording_metadata_from_name(path.stem)
        label_counts[label] += 1
        if label == "stable" and efficiency in stable_efficiency_counts:
            stable_efficiency_counts[efficiency] += 1

    summary = {
        "total_count": len(npz_paths),
        "label_counts": dict(sorted(label_counts.items())),
        "stable_efficiency_counts": {key: stable_efficiency_counts[key] for key in ("1", "0", "-1")},
        "updated_at": time.strftime("%Y-%m-%d_%H-%M-%S"),
    }

    summary_path = save_dir / "recording_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return summary_path


def _recording_metadata_from_name(stem):
    parts = stem.split("_")
    efficiency = parts[-1] if parts and parts[-1] in {"1", "0", "-1"} else None
    label_end = -1 if efficiency is not None else len(parts)
    label_parts = parts[1:label_end]
    label = "_".join(label_parts).replace("-", "_") or "unknown"
    return label, efficiency


def _load_replay_prefix():
    env_path = _find_env_path()
    if env_path is None:
        raise ValueError("Missing .env file. Create .env with REPLAY_PREFIX=A.")

    values = {}
    with env_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")

    prefix = values.get("REPLAY_PREFIX", "").upper()
    if len(prefix) != 1 or not ("A" <= prefix <= "Z"):
        raise ValueError("REPLAY_PREFIX in .env must be one uppercase letter from A to Z.")
    return prefix


def _find_env_path():
    candidates = []
    for base in [Path.cwd(), Path(__file__).resolve().parents[3]]:
        candidates.extend(parent / ".env" for parent in [base, *base.parents])

    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.exists():
            return path
    return None
