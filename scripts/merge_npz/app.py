#!/usr/bin/env python3
"""Local web UI for building SAC replay buffers from recorded npz files."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import tomllib
import uuid
import webbrowser
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from advanced_lunar_lander.rewards import compute_lander_reward


REQUIRED_KEYS = ("states", "actions", "rewards", "next_states", "dones")
DEFAULT_OUTPUT = "train/total_replay_buffer.npz"
DEFAULT_REWARD_CONFIG = ROOT / "configs" / "env" / "default_solar_system_random.toml"
LOCAL_VELOCITY_X_INDEX = 15


@dataclass
class ReplayRecord:
    id: str
    stem: str
    npz_path: str
    person: str
    label: str
    efficiency: str | None
    size: int
    state_dim: int
    action_dim: int
    zip_size: int
    has_jsonl: bool
    has_csv: bool


@dataclass
class ZipSession:
    zip_path: Path
    filename: str
    records: list[ReplayRecord]
    summaries: dict[str, Any]


SESSIONS: dict[str, ZipSession] = {}


def parse_replay_name(stem: str) -> tuple[str, str | None]:
    parts = stem.split("_")
    if len(parts) < 2:
        return "unknown", None

    maybe_efficiency = parts[-1]
    if maybe_efficiency in {"1", "0", "-1"}:
        label = "_".join(parts[1:-1])
        efficiency = maybe_efficiency
    else:
        label = "_".join(parts[1:])
        efficiency = None

    return label.replace("-", "_") or "unknown", efficiency


def person_from_zip_path(path: str) -> str:
    parts = path.split("/")
    if len(parts) >= 3 and parts[0] == "Human_Play_Data":
        return parts[1]
    if len(parts) >= 2:
        return parts[-3] if parts[-2] == "npz" else parts[0]
    return "unknown"


def paired_metadata_path(npz_path: str, folder: str, suffix: str) -> str:
    base = npz_path.rsplit("/", 2)[0]
    stem = Path(npz_path).stem
    return f"{base}/{folder}/{stem}.{suffix}"


def load_target_planet(config_path: Path) -> str:
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    return str(raw["mission"]["target_planet"])


def load_reward_context(config_path: Path) -> tuple[str, str, float]:
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    return str(raw["mission"]["source_planet"]), str(raw["mission"]["target_planet"]), float(raw["ship"]["radius"])


def current_reward_fingerprint() -> str:
    reward_path = ROOT / "src" / "advanced_lunar_lander" / "rewards.py"
    return hashlib.sha256(reward_path.read_bytes()).hexdigest()


def index_zip(zip_path: Path) -> tuple[list[ReplayRecord], dict[str, Any]]:
    records: list[ReplayRecord] = []
    summaries: dict[str, Any] = {}

    with zipfile.ZipFile(zip_path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        name_set = set(names)

        for name in names:
            if name.endswith("recording_summary.json"):
                try:
                    summaries[name] = json.loads(archive.read(name).decode("utf-8"))
                except Exception as exc:  # noqa: BLE001 - surfaced in the UI summary.
                    summaries[name] = {"error": str(exc)}

        npz_names = sorted(name for name in names if name.endswith(".npz"))
        duplicate_stems = Counter(Path(name).stem for name in npz_names)

        for name in npz_names:
            stem = Path(name).stem
            label, efficiency = parse_replay_name(stem)
            person = person_from_zip_path(name)
            info = archive.getinfo(name)

            try:
                with np.load(io.BytesIO(archive.read(name))) as data:
                    missing = [key for key in REQUIRED_KEYS if key not in data.files]
                    if missing:
                        raise ValueError(f"missing required keys: {', '.join(missing)}")

                    states_shape = data["states"].shape
                    actions_shape = data["actions"].shape
                    size = int(data["size"]) if "size" in data.files else int(states_shape[0])
                    state_dim = int(states_shape[1])
                    action_dim = int(actions_shape[1])
            except Exception as exc:  # noqa: BLE001 - keep scanning other files.
                records.append(
                    ReplayRecord(
                        id=name,
                        stem=stem,
                        npz_path=name,
                        person=person,
                        label=f"unreadable: {exc}",
                        efficiency=None,
                        size=0,
                        state_dim=0,
                        action_dim=0,
                        zip_size=info.file_size,
                        has_jsonl=False,
                        has_csv=False,
                    )
                )
                continue

            jsonl_path = paired_metadata_path(name, "jsonl", "jsonl")
            csv_path = paired_metadata_path(name, "csv", "csv")
            record_id = stem if duplicate_stems[stem] == 1 else name

            records.append(
                ReplayRecord(
                    id=record_id,
                    stem=stem,
                    npz_path=name,
                    person=person,
                    label=label,
                    efficiency=efficiency,
                    size=size,
                    state_dim=state_dim,
                    action_dim=action_dim,
                    zip_size=info.file_size,
                    has_jsonl=jsonl_path in name_set,
                    has_csv=csv_path in name_set,
                )
            )

    return records, summaries


def summarize_records(records: list[ReplayRecord]) -> dict[str, Any]:
    readable = [record for record in records if record.size > 0]
    return {
        "record_count": len(readable),
        "transition_count": sum(record.size for record in readable),
        "people": dict(Counter(record.person for record in readable)),
        "labels": dict(Counter(record.label for record in readable)),
        "stable_efficiency": dict(
            Counter(record.efficiency for record in readable if record.label == "stable")
        ),
        "dims": dict(
            Counter(f"{record.state_dim}x{record.action_dim}" for record in readable)
        ),
        "unreadable_count": len(records) - len(readable),
    }


def recompute_rewards_from_jsonl_text(
    *,
    stem: str,
    arrays: dict[str, np.ndarray],
    jsonl_text: str,
    source_planet: str,
    target_planet: str,
    ship_radius: float,
) -> np.ndarray:
    step_records = load_step_records_from_jsonl_text(stem, jsonl_text, source_planet, ship_radius)
    size = int(arrays["size"]) if "size" in arrays else int(arrays["states"].shape[0])
    if len(step_records) != size:
        raise ValueError(f"{stem}: jsonl steps {len(step_records)} != npz size {size}")

    next_states = arrays["next_states"]
    if next_states.shape[1] <= LOCAL_VELOCITY_X_INDEX:
        raise ValueError(
            f"{stem}: next_states does not contain local_velocity_x at index {LOCAL_VELOCITY_X_INDEX}"
        )

    new_rewards = np.empty_like(arrays["rewards"], dtype=np.float32)
    for index, item in enumerate(step_records):
        record = item["record"]
        info = record["info"]
        ship = info["ship"]
        action = record.get("action")
        if action is None:
            action = info.get("requested_action")

        new_rewards[index, 0] = compute_lander_reward(
            previous_target_distance=item["previous_target_distance"],
            target_distance=info["target_distance"],
            previous_source_distance=item["previous_source_distance"],
            source_distance=item["source_distance"],
            action=action,
            angular_velocity=ship["angular_velocity"],
            local_velocity_x=next_states[index, LOCAL_VELOCITY_X_INDEX],
            leg_contacts=ship["leg_contacts"],
            contact=info.get("contact"),
            success=bool(info.get("success", False)),
            terminated=bool(record.get("terminated", False)),
            truncated=bool(record.get("truncated", False)),
            status=str(info.get("status", "")),
            target_planet=target_planet,
        )

    return new_rewards


def load_step_records_from_jsonl_text(
    stem: str,
    jsonl_text: str,
    source_planet: str,
    ship_radius: float,
) -> list[dict[str, Any]]:
    previous_target_by_episode: dict[int, float] = {}
    previous_source_by_episode: dict[int, float] = {}
    step_records: list[dict[str, Any]] = []

    for line_number, line in enumerate(jsonl_text.splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        episode = int(record["episode"])
        step = int(record["step"])
        info = record.get("info") or {}

        if step < 0:
            reset_info = info.get("reset") if isinstance(info, dict) else None
            if reset_info is not None and "target_distance" in reset_info:
                previous_target_by_episode[episode] = float(reset_info["target_distance"])
            if reset_info is not None:
                previous_source_by_episode[episode] = source_distance_from_info(
                    reset_info,
                    source_planet,
                    ship_radius,
                )
            continue

        if episode not in previous_target_by_episode:
            raise ValueError(f"{stem}:{line_number}: missing reset target_distance for episode {episode}")
        if episode not in previous_source_by_episode:
            raise ValueError(f"{stem}:{line_number}: missing reset source_distance for episode {episode}")

        previous_target_distance = previous_target_by_episode[episode]
        previous_source_distance = previous_source_by_episode[episode]
        if "target_distance" not in info:
            raise ValueError(f"{stem}:{line_number}: missing target_distance")
        source_distance = source_distance_from_info(info, source_planet, ship_radius)

        step_records.append(
            {
                "record": record,
                "previous_target_distance": previous_target_distance,
                "previous_source_distance": previous_source_distance,
                "source_distance": source_distance,
            }
        )
        previous_target_by_episode[episode] = float(info["target_distance"])
        previous_source_by_episode[episode] = source_distance

    return step_records


def source_distance_from_info(info: dict[str, Any], source_planet: str, ship_radius: float) -> float:
    if "source_distance" in info:
        return float(info["source_distance"])

    ship = info.get("ship")
    bodies = info.get("bodies")
    if not isinstance(ship, dict) or not isinstance(bodies, list):
        raise KeyError("source_distance requires info['ship'] and info['bodies']")

    ship_position = np.asarray(ship["position"], dtype=np.float64)
    for body in bodies:
        if isinstance(body, dict) and body.get("name") == source_planet:
            body_position = np.asarray(body["position"], dtype=np.float64)
            return float(np.linalg.norm(ship_position - body_position) - float(body["radius"]) - ship_radius)
    raise KeyError(f"Unable to find source body {source_planet}")


def merge_records(
    session: ZipSession,
    selected_paths: list[str],
    output_path: Path,
    target_max_size: int | None = None,
    recompute_rewards: bool = True,
    reward_config_path: Path = DEFAULT_REWARD_CONFIG,
    source_zip_path: Path | None = None,
) -> dict[str, Any]:
    selected = {path for path in selected_paths}
    if not selected:
        raise ValueError("No replay files selected.")

    known_paths = {record.npz_path for record in session.records}
    unknown = sorted(selected - known_paths)
    if unknown:
        raise ValueError(f"Unknown replay path(s): {', '.join(unknown[:3])}")

    combined: dict[str, list[np.ndarray]] = defaultdict(list)
    source_records = [record for record in session.records if record.npz_path in selected]

    state_dim: int | None = None
    action_dim: int | None = None
    recomputed_files = 0
    source_planet, target_planet, ship_radius = (
        load_reward_context(reward_config_path) if recompute_rewards else (None, None, None)
    )

    with zipfile.ZipFile(session.zip_path) as archive:
        for record in source_records:
            with np.load(io.BytesIO(archive.read(record.npz_path))) as data:
                for key in REQUIRED_KEYS:
                    if key not in data.files:
                        raise ValueError(f"{record.stem} is missing {key}.")

                arrays = {key: np.asarray(data[key]) for key in data.files}

                current_state_dim = int(data["states"].shape[1])
                current_action_dim = int(data["actions"].shape[1])
                if state_dim is None:
                    state_dim = current_state_dim
                    action_dim = current_action_dim
                elif state_dim != current_state_dim or action_dim != current_action_dim:
                    raise ValueError(
                        "Selected files have mixed dimensions: "
                        f"expected {state_dim}x{action_dim}, got "
                        f"{current_state_dim}x{current_action_dim} in {record.stem}."
                    )

                if recompute_rewards:
                    jsonl_path = paired_metadata_path(record.npz_path, "jsonl", "jsonl")
                    if jsonl_path not in archive.namelist():
                        raise ValueError(
                            f"{record.stem}: reward recompute is enabled but matching jsonl is missing: {jsonl_path}"
                        )
                    jsonl_text = archive.read(jsonl_path).decode("utf-8")
                    arrays["rewards"] = recompute_rewards_from_jsonl_text(
                        stem=record.stem,
                        arrays=arrays,
                        jsonl_text=jsonl_text,
                        source_planet=str(source_planet),
                        target_planet=str(target_planet),
                        ship_radius=float(ship_radius),
                    )
                    recomputed_files += 1

                for key, value in arrays.items():
                    if value.shape == ():
                        continue
                    combined[key].append(value)

    final: dict[str, np.ndarray] = {}
    for key, arrays in combined.items():
        final[key] = np.concatenate(arrays, axis=0)

    if "states" not in final:
        raise ValueError("No state arrays were collected from the selected files.")

    total_samples = int(final["states"].shape[0])
    if target_max_size is None:
        target_max_size = total_samples
    target_max_size = int(target_max_size)
    if target_max_size <= 0:
        raise ValueError("Target buffer max_size must be greater than 0.")
    if total_samples >= target_max_size:
        raise ValueError(
            "Selected transitions must be smaller than the SAC replay buffer max_size. "
            f"selected={total_samples}, target_max_size={target_max_size}. "
            "Increase configs/sac/... buffer.max_size or select fewer files so training can append "
            "new environment steps without immediately overwriting loaded replay data."
        )

    final["ptr"] = np.array(total_samples, dtype=np.int64)
    final["max_size"] = np.array(target_max_size, dtype=np.int64)
    final["size"] = np.array(total_samples, dtype=np.int64)
    final["state_dim"] = np.array(state_dim if state_dim is not None else 0, dtype=np.int64)
    final["action_dim"] = np.array(action_dim if action_dim is not None else 0, dtype=np.int64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **final)

    summary_source_zip_path = source_zip_path
    if summary_source_zip_path is None:
        filename_path = Path(session.filename).expanduser()
        summary_source_zip_path = filename_path if filename_path.exists() else session.zip_path

    summary = {
        "output_path": str(output_path),
        "selected_file_count": len(source_records),
        "transition_count": total_samples,
        "target_buffer_max_size": target_max_size,
        "append_headroom": target_max_size - total_samples,
        "ptr": total_samples,
        "recompute_rewards": recompute_rewards,
        "reward_config_path": str(reward_config_path),
        "reward_fingerprint": current_reward_fingerprint() if recompute_rewards else None,
        "target_planet": target_planet,
        "recomputed_file_count": recomputed_files,
        "source_zip_path": str(summary_source_zip_path),
        "source_zip_filename": session.filename,
        "state_dim": int(final["state_dim"]),
        "action_dim": int(final["action_dim"]),
        "people": dict(Counter(record.person for record in source_records)),
        "labels": dict(Counter(record.label for record in source_records)),
        "stable_efficiency": dict(
            Counter(record.efficiency for record in source_records if record.label == "stable")
        ),
        "sources": [record.npz_path for record in source_records],
    }

    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def parse_multipart_file(handler: BaseHTTPRequestHandler) -> tuple[str, bytes]:
    content_type = handler.headers.get("Content-Type", "")
    marker = "boundary="
    if marker not in content_type:
        raise ValueError("Expected multipart form data.")

    boundary = content_type.split(marker, 1)[1].strip().strip('"').encode()
    length = int(handler.headers.get("Content-Length", "0"))
    body = handler.rfile.read(length)
    delimiter = b"--" + boundary

    for part in body.split(delimiter):
        if b"\r\n\r\n" not in part:
            continue
        raw_headers, payload = part.split(b"\r\n\r\n", 1)
        if b'name="zipfile"' not in raw_headers:
            continue

        filename = "uploaded.zip"
        for header_line in raw_headers.split(b"\r\n"):
            if b"filename=" in header_line:
                text = header_line.decode("utf-8", errors="replace")
                filename = text.split("filename=", 1)[1].strip().strip('"')
                break

        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        return filename, payload

    raise ValueError("No zipfile field found in upload.")


class MergeNpzHandler(BaseHTTPRequestHandler):
    server_version = "MergeNPZ/0.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[merge_npz] {self.address_string()} - {format % args}")

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            self.send_html(INDEX_HTML)
            return
        self.send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        try:
            if self.path == "/api/index":
                self.handle_index()
                return
            if self.path == "/api/merge":
                self.handle_merge()
                return
            self.send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:  # noqa: BLE001 - convert local tool errors to JSON.
            self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def handle_index(self) -> None:
        filename, payload = parse_multipart_file(self)
        if not payload:
            raise ValueError("Uploaded zip file is empty.")

        session_id = uuid.uuid4().hex
        session_dir = Path(tempfile.mkdtemp(prefix="merge_npz_"))
        zip_path = session_dir / "source.zip"
        zip_path.write_bytes(payload)

        records, summaries = index_zip(zip_path)
        session = ZipSession(zip_path=zip_path, filename=filename, records=records, summaries=summaries)
        SESSIONS[session_id] = session

        self.send_json(
            {
                "session_id": session_id,
                "filename": filename,
                "summary": summarize_records(records),
                "recording_summaries": summaries,
                "records": [asdict(record) for record in records],
                "default_output": DEFAULT_OUTPUT,
            }
        )

    def handle_merge(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))

        session_id = payload.get("session_id")
        if session_id not in SESSIONS:
            raise ValueError("Unknown or expired zip session. Re-index the zip file.")

        selected = payload.get("selected_paths") or []
        output_text = payload.get("output_path") or DEFAULT_OUTPUT
        target_max_size = payload.get("target_max_size")
        recompute_rewards = bool(payload.get("recompute_rewards", True))
        reward_config_text = payload.get("reward_config_path") or str(DEFAULT_REWARD_CONFIG)
        source_zip_text = payload.get("source_zip_path") or ""
        output_path = Path(output_text).expanduser()
        reward_config_path = Path(reward_config_text).expanduser()
        source_zip_path = Path(source_zip_text).expanduser() if source_zip_text else None

        result = merge_records(
            SESSIONS[session_id],
            selected,
            output_path,
            target_max_size,
            recompute_rewards,
            reward_config_path,
            source_zip_path,
        )
        self.send_json(result)

    def send_html(self, html: str) -> None:
        encoded = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def send_json(self, data: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


INDEX_HTML = r"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SAC Replay Merge Studio</title>
  <style>
    :root {
      --bg: #eef2f6;
      --ink: #17202a;
      --muted: #667586;
      --line: #d3dbe5;
      --panel: #f8fafc;
      --panel-2: #e6edf5;
      --accent: #2563eb;
      --accent-2: #0f766e;
      --danger: #b42318;
      --shadow: 0 22px 58px rgba(31, 42, 55, 0.12);
      font-family: ui-sans-serif, "Avenir Next", "Segoe UI", sans-serif;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      background:
        radial-gradient(circle at 12% 8%, rgba(37, 99, 235, 0.13), transparent 32rem),
        radial-gradient(circle at 88% 2%, rgba(15, 118, 110, 0.11), transparent 28rem),
        linear-gradient(140deg, var(--bg), #f8fafc 52%, #e5ebf3);
      color: var(--ink);
      min-height: 100vh;
    }

    main {
      width: min(1420px, calc(100vw - 40px));
      margin: 0 auto;
      padding: 22px 0 44px;
    }

    .hero {
      display: grid;
      grid-template-columns: 0.9fr 1.1fr;
      gap: 16px;
      align-items: stretch;
      margin-bottom: 18px;
    }

    .hero-card, .panel {
      background: rgba(248, 250, 252, 0.86);
      border: 1px solid rgba(211, 219, 229, 0.92);
      border-radius: 22px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(14px);
    }

    .hero-card {
      padding: 22px;
      position: relative;
      overflow: hidden;
    }

    .hero-card::after {
      content: "";
      position: absolute;
      right: -92px;
      top: -114px;
      width: 230px;
      height: 230px;
      border-radius: 44%;
      background: conic-gradient(from 160deg, rgba(37,99,235,.18), rgba(15,118,110,.14), transparent);
      transform: rotate(-12deg);
    }

    h1 {
      margin: 0 0 12px;
      font-family: Georgia, "Times New Roman", serif;
      font-size: clamp(25px, 3vw, 42px);
      line-height: 1;
      letter-spacing: -0.045em;
      max-width: 620px;
    }

    .lead {
      margin: 0;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.55;
      max-width: 780px;
    }

    .upload-box {
      padding: 18px;
      display: grid;
      align-content: center;
      gap: 16px;
    }

    .file-input {
      position: relative;
      border: 1.5px dashed #b7c4d4;
      border-radius: 18px;
      padding: 18px;
      background: rgba(255,255,255,.55);
    }

    input[type="file"] { width: 100%; }

    .button-row, .filters, .actions {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
    }

    button {
      border: 0;
      border-radius: 999px;
      padding: 11px 17px;
      color: white;
      background: var(--ink);
      font-weight: 750;
      letter-spacing: -0.01em;
      cursor: pointer;
      transition: transform .16s ease, box-shadow .16s ease, opacity .16s ease;
    }

    button:hover { transform: translateY(-1px); box-shadow: 0 10px 24px rgba(25,33,31,.15); }
    button:disabled { opacity: .48; cursor: not-allowed; transform: none; box-shadow: none; }
    button.secondary { background: #ded3bd; color: var(--ink); }
    button.accent { background: var(--accent); }
    button.warn { background: var(--accent-2); }

    .panel {
      padding: 20px;
      margin-top: 18px;
    }

    .stats {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-top: 18px;
    }

    .stat {
      background: rgba(255,255,255,.62);
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: 16px;
    }

    .stat strong {
      display: block;
      font-size: 28px;
      letter-spacing: -0.04em;
      margin-bottom: 5px;
    }

    .stat span { color: var(--muted); font-size: 13px; font-weight: 700; }

    .filters {
      align-items: end;
      margin-bottom: 14px;
    }

    label {
      display: grid;
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: .055em;
    }

    input[type="text"], input[type="number"], select {
      min-height: 41px;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,.82);
      padding: 9px 12px;
      color: var(--ink);
      font: inherit;
      min-width: 150px;
    }

    .wide { min-width: min(520px, 100%); flex: 1; }
    .output { min-width: min(680px, 100%); flex: 1; }

    .config-path { min-width: min(520px, 100%); flex: 1; }

    .check-label {
      min-height: 41px;
      display: flex;
      grid-template-columns: none;
      align-items: center;
      gap: 9px;
      padding: 9px 12px;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,.82);
      color: var(--ink);
      text-transform: none;
      letter-spacing: 0;
      font-size: 14px;
      font-weight: 750;
    }

    .table-shell {
      overflow: auto;
      max-height: 560px;
      border: 1px solid var(--line);
      border-radius: 22px;
      background: rgba(255,255,255,.62);
    }

    .list-summary {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      margin-bottom: 12px;
      padding: 12px 14px;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: rgba(255,255,255,.62);
      color: var(--muted);
      font-weight: 750;
      flex-wrap: wrap;
    }

    .list-summary strong {
      color: var(--ink);
      font-size: 18px;
      letter-spacing: -0.02em;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      min-width: 980px;
    }

    th, td {
      padding: 12px 14px;
      border-bottom: 1px solid rgba(211,219,229,.78);
      text-align: left;
      font-size: 14px;
      white-space: nowrap;
    }

    th {
      position: sticky;
      top: 0;
      background: #e8eef6;
      z-index: 1;
      color: #4e574f;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: .06em;
    }

    tr:hover td { background: rgba(37,99,235,.055); }
    .pill {
      display: inline-flex;
      align-items: center;
      border-radius: 999px;
      padding: 4px 9px;
      background: #e6edf5;
      color: #334155;
      font-weight: 800;
      font-size: 12px;
    }
    .pill.good { background: rgba(37,99,235,.12); color: var(--accent); }
    .pill.bad { background: rgba(180,35,24,.11); color: var(--danger); }
    .muted { color: var(--muted); }
    .status {
      min-height: 22px;
      color: var(--muted);
      font-weight: 650;
      margin-top: 8px;
      white-space: pre-wrap;
    }

    @media (max-width: 880px) {
      main { width: min(100vw - 24px, 1420px); padding-top: 18px; }
      .hero { grid-template-columns: 1fr; }
      .stats { grid-template-columns: repeat(2, 1fr); }
      .hero-card { padding: 24px; }
    }
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <div class="hero-card">
        <h1>SAC Replay Merge Studio</h1>
        <p class="lead">
          Human play zip을 열어 replay를 인덱싱하고, label·player·efficiency·step 수로 고른 뒤
          SAC가 바로 읽을 수 있는 하나의 compressed npz replay buffer로 저장합니다.
        </p>
      </div>

      <div class="hero-card upload-box">
        <div class="file-input">
          <label>Human play zip 선택
            <input id="zipFile" type="file" accept=".zip">
          </label>
        </div>
        <label>원본 zip 경로
          <input id="sourceZipPath" type="text" placeholder="Human_Play_Data.zip">
        </label>
        <div class="button-row">
          <button id="indexBtn" class="accent">Zip 열기</button>
          <button id="resetBtn" class="secondary">초기화</button>
        </div>
        <div id="uploadStatus" class="status">zip을 선택하면 내부 npz 목록을 서버가 로컬 세션으로 읽습니다.</div>
      </div>
    </section>

    <section class="panel">
      <div class="stats">
        <div class="stat"><strong id="statFiles">0</strong><span>indexed npz</span></div>
        <div class="stat"><strong id="statTransitions">0</strong><span>total transitions</span></div>
        <div class="stat"><strong id="statSelected">0</strong><span>selected files</span></div>
        <div class="stat"><strong id="statSelectedSteps">0</strong><span>selected transitions</span></div>
      </div>
    </section>

    <section class="panel">
      <div class="filters">
        <label class="wide">검색
          <input id="searchInput" type="text" placeholder="npz 이름, 경로, 사람 이름 검색">
        </label>
        <label>Player
          <select id="personFilter"><option value="">All</option></select>
        </label>
        <label>Label
          <select id="labelFilter"><option value="">All</option></select>
        </label>
        <label>Efficiency
          <select id="effFilter">
            <option value="">All</option>
            <option value="1">1</option>
            <option value="0">0</option>
            <option value="-1">-1</option>
            <option value="none">None</option>
          </select>
        </label>
        <label>Min steps
          <input id="minSteps" type="number" min="0" placeholder="0">
        </label>
        <label>Max steps
          <input id="maxSteps" type="number" min="0" placeholder="∞">
        </label>
      </div>

      <div class="actions">
        <button id="selectVisible" class="secondary">보이는 항목 선택</button>
        <button id="clearVisible" class="secondary">보이는 항목 해제</button>
        <button id="selectStable1" class="warn">stable_1 선택</button>
        <button id="clearAll" class="secondary">전체 해제</button>
      </div>
    </section>

    <section class="panel">
      <div class="list-summary">
        <span>현재 리스트 <strong id="visibleCount">0</strong>개 / 전체 <strong id="totalCount">0</strong>개</span>
        <span>선택 <strong id="inlineSelectedCount">0</strong>개, <strong id="inlineSelectedSteps">0</strong> transitions</span>
        <span>append headroom <strong id="inlineHeadroom">1,000,000</strong></span>
      </div>
      <div class="table-shell">
        <table>
          <thead>
            <tr>
              <th>Use</th>
              <th>NPZ name</th>
              <th>Player</th>
              <th>Label</th>
              <th>Eff</th>
              <th>Steps</th>
              <th>Dims</th>
              <th>Pairs</th>
              <th>Zip path</th>
            </tr>
          </thead>
          <tbody id="recordBody">
            <tr><td colspan="9" class="muted">아직 zip을 열지 않았습니다.</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="panel">
      <div class="actions">
        <label class="output">저장 위치
          <input id="outputPath" type="text" value="train/total_replay_buffer.npz">
        </label>
        <label>SAC buffer.max_size
          <input id="bufferMaxSize" type="number" min="1" value="1000000">
        </label>
        <label class="check-label">
          <input id="recomputeRewards" type="checkbox" checked>
          최신 reward function으로 재계산
        </label>
        <label class="config-path">Reward config
          <input id="rewardConfigPath" type="text" value="configs/env/default_solar_system_random.toml">
        </label>
        <button id="mergeBtn" class="accent" disabled>선택 항목 merge 저장</button>
      </div>
      <div id="mergeStatus" class="status"></div>
    </section>
  </main>

  <script>
    const state = {
      sessionId: null,
      records: [],
      filtered: [],
      selected: new Set()
    };

    const $ = (id) => document.getElementById(id);
    const fmt = (n) => Number(n || 0).toLocaleString();

    function setStatus(id, text) {
      $(id).textContent = text;
    }

    function uniqueValues(key) {
      return [...new Set(state.records.map((record) => record[key]).filter(Boolean))].sort();
    }

    function fillSelect(id, values) {
      const select = $(id);
      const current = select.value;
      select.innerHTML = '<option value="">All</option>' + values.map((value) => (
        `<option value="${escapeHtml(value)}">${escapeHtml(value)}</option>`
      )).join('');
      select.value = values.includes(current) ? current : '';
    }

    function escapeHtml(value) {
      return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
      }[ch]));
    }

    function recordMatches(record) {
      const q = $('searchInput').value.trim().toLowerCase();
      const person = $('personFilter').value;
      const label = $('labelFilter').value;
      const eff = $('effFilter').value;
      const minSteps = Number($('minSteps').value || 0);
      const maxSteps = $('maxSteps').value === '' ? Infinity : Number($('maxSteps').value);

      const haystack = `${record.stem} ${record.npz_path} ${record.person}`.toLowerCase();
      if (q && !haystack.includes(q)) return false;
      if (person && record.person !== person) return false;
      if (label && record.label !== label) return false;
      if (eff === 'none' && record.efficiency !== null) return false;
      if (eff && eff !== 'none' && record.efficiency !== eff) return false;
      if (record.size < minSteps) return false;
      if (record.size > maxSteps) return false;
      return true;
    }

    function applyFilters() {
      state.filtered = state.records.filter(recordMatches);
      renderTable();
      updateStats();
    }

    function renderTable() {
      const body = $('recordBody');
      if (!state.records.length) {
        body.innerHTML = '<tr><td colspan="9" class="muted">아직 zip을 열지 않았습니다.</td></tr>';
        return;
      }
      if (!state.filtered.length) {
        body.innerHTML = '<tr><td colspan="9" class="muted">필터 조건에 맞는 replay가 없습니다.</td></tr>';
        return;
      }

      body.innerHTML = state.filtered.map((record) => {
        const checked = state.selected.has(record.npz_path) ? 'checked' : '';
        const labelClass = record.label === 'stable' ? 'good' : (record.label.includes('unreadable') ? 'bad' : '');
        const pairs = [
          record.has_jsonl ? 'jsonl' : '',
          record.has_csv ? 'csv' : ''
        ].filter(Boolean).join(' + ') || '-';
        return `
          <tr>
            <td><input type="checkbox" data-path="${escapeHtml(record.npz_path)}" ${checked}></td>
            <td><strong>${escapeHtml(record.stem)}</strong></td>
            <td>${escapeHtml(record.person)}</td>
            <td><span class="pill ${labelClass}">${escapeHtml(record.label)}</span></td>
            <td>${record.efficiency === null ? '<span class="muted">-</span>' : escapeHtml(record.efficiency)}</td>
            <td>${fmt(record.size)}</td>
            <td>${record.state_dim} x ${record.action_dim}</td>
            <td>${pairs}</td>
            <td class="muted">${escapeHtml(record.npz_path)}</td>
          </tr>
        `;
      }).join('');

      body.querySelectorAll('input[type="checkbox"]').forEach((box) => {
        box.addEventListener('change', (event) => {
          const path = event.target.dataset.path;
          if (event.target.checked) state.selected.add(path);
          else state.selected.delete(path);
          updateStats();
        });
      });
    }

    function updateStats() {
      const selectedRecords = state.records.filter((record) => state.selected.has(record.npz_path));
      const selectedSteps = selectedRecords.reduce((sum, record) => sum + record.size, 0);
      const targetMaxSize = Number($('bufferMaxSize').value || 0);
      const headroom = targetMaxSize - selectedSteps;
      $('statFiles').textContent = fmt(state.records.length);
      $('statTransitions').textContent = fmt(state.records.reduce((sum, record) => sum + record.size, 0));
      $('statSelected').textContent = fmt(selectedRecords.length);
      $('statSelectedSteps').textContent = fmt(selectedSteps);
      $('visibleCount').textContent = fmt(state.filtered.length);
      $('totalCount').textContent = fmt(state.records.length);
      $('inlineSelectedCount').textContent = fmt(selectedRecords.length);
      $('inlineSelectedSteps').textContent = fmt(selectedSteps);
      $('inlineHeadroom').textContent = fmt(headroom);
      $('inlineHeadroom').style.color = headroom > 0 ? 'var(--ink)' : 'var(--danger)';
      $('mergeBtn').disabled = !state.sessionId || selectedRecords.length === 0 || headroom <= 0;
    }

    async function indexZip() {
      const file = $('zipFile').files[0];
      if (!file) {
        setStatus('uploadStatus', '먼저 zip 파일을 선택해주세요.');
        return;
      }

      const form = new FormData();
      form.append('zipfile', file);
      if (!$('sourceZipPath').value.trim()) $('sourceZipPath').value = file.name;
      setStatus('uploadStatus', `업로드 및 인덱싱 중... (${file.name}, ${fmt(file.size)} bytes)`);

      const response = await fetch('/api/index', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'index failed');

      state.sessionId = data.session_id;
      state.records = data.records.filter((record) => record.size > 0);
      state.selected = new Set();
      $('outputPath').value = data.default_output || $('outputPath').value;
      fillSelect('personFilter', uniqueValues('person'));
      fillSelect('labelFilter', uniqueValues('label'));
      applyFilters();

      const summary = data.summary || {};
      setStatus(
        'uploadStatus',
        `인덱싱 완료: ${fmt(summary.record_count)} npz, ${fmt(summary.transition_count)} transitions\n` +
        `labels: ${JSON.stringify(summary.labels || {})}`
      );
    }

    async function mergeSelected() {
      const selected = [...state.selected];
      if (!selected.length) return;

      setStatus('mergeStatus', `병합 중... ${fmt(selected.length)} files`);
      const response = await fetch('/api/merge', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: state.sessionId,
          selected_paths: selected,
          output_path: $('outputPath').value,
          target_max_size: Number($('bufferMaxSize').value || 0),
          recompute_rewards: $('recomputeRewards').checked,
          reward_config_path: $('rewardConfigPath').value,
          source_zip_path: $('sourceZipPath').value
        })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'merge failed');

      setStatus(
        'mergeStatus',
        `저장 완료: ${data.output_path}\n` +
        `summary: ${data.summary_path}\n` +
        `${fmt(data.selected_file_count)} files, ${fmt(data.transition_count)} transitions, dims ${data.state_dim}x${data.action_dim}\n` +
        `ptr=${fmt(data.ptr)}, max_size=${fmt(data.target_buffer_max_size)}, append headroom=${fmt(data.append_headroom)}\n` +
        `reward recompute=${data.recompute_rewards ? 'on' : 'off'}, recomputed files=${fmt(data.recomputed_file_count || 0)}, target=${data.target_planet || '-'}`
      );
    }

    $('indexBtn').addEventListener('click', () => indexZip().catch((error) => setStatus('uploadStatus', `오류: ${error.message}`)));
    $('mergeBtn').addEventListener('click', () => mergeSelected().catch((error) => setStatus('mergeStatus', `오류: ${error.message}`)));
    $('resetBtn').addEventListener('click', () => {
      state.sessionId = null;
      state.records = [];
      state.filtered = [];
      state.selected = new Set();
      $('zipFile').value = '';
      fillSelect('personFilter', []);
      fillSelect('labelFilter', []);
      applyFilters();
      setStatus('uploadStatus', '초기화했습니다. 새 zip을 선택해주세요.');
      setStatus('mergeStatus', '');
    });

    ['searchInput', 'personFilter', 'labelFilter', 'effFilter', 'minSteps', 'maxSteps', 'bufferMaxSize'].forEach((id) => {
      $(id).addEventListener('input', applyFilters);
      $(id).addEventListener('change', applyFilters);
    });

    $('selectVisible').addEventListener('click', () => {
      state.filtered.forEach((record) => state.selected.add(record.npz_path));
      renderTable();
      updateStats();
    });
    $('clearVisible').addEventListener('click', () => {
      state.filtered.forEach((record) => state.selected.delete(record.npz_path));
      renderTable();
      updateStats();
    });
    $('selectStable1').addEventListener('click', () => {
      state.records.filter((record) => record.label === 'stable' && record.efficiency === '1')
        .forEach((record) => state.selected.add(record.npz_path));
      applyFilters();
    });
    $('clearAll').addEventListener('click', () => {
      state.selected = new Set();
      renderTable();
      updateStats();
    });
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local web UI for merging replay npz files from a zip.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser automatically.")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), MergeNpzHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Merge NPZ web UI running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping merge NPZ web UI.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
