from pathlib import Path
from math import cos, sin
import json

import numpy as np
import pygame


SHIP_FEATURES = 21
BODY_FEATURES = 11


class ReplayViewer:
    def __init__(self, replay_path, width=960, height=720, fps=30):
        self.replay_path = Path(replay_path)
        data = np.load(self.replay_path)
        self.states = data["states"]
        self.actions = data["actions"]
        self.rewards = data["rewards"].reshape(-1)
        self.dones = data["dones"].reshape(-1)
        self.size = int(data["size"]) if "size" in data else len(self.states)
        self.width = width
        self.height = height
        self.fps = fps
        self.index = 0
        self.paused = False
        self.info_rows = self._load_infos()

        if self.size <= 0:
            raise ValueError("Replay is empty.")

    def run(self):
        pygame.init()
        pygame.display.set_caption(f"Replay Viewer - {self.replay_path.name}")
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 22)
        self.small_font = pygame.font.SysFont(None, 18)

        running = True
        while running:
            self.clock.tick(self.fps)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = self._handle_keydown(event)

            self._draw()
            pygame.display.flip()

            if not self.paused:
                self.index += 1
                if self.index >= self.size:
                    self.index = self.size - 1
                    self.paused = True

        pygame.quit()

    def _handle_keydown(self, event):
        if event.key == pygame.K_ESCAPE:
            return False
        if event.key == pygame.K_SPACE:
            self.paused = not self.paused
        elif event.key == pygame.K_r:
            self.index = 0
            self.paused = False
        elif event.key == pygame.K_RIGHT:
            self.index = min(self.size - 1, self.index + 1)
            self.paused = True
        elif event.key == pygame.K_LEFT:
            self.index = max(0, self.index - 1)
            self.paused = True
        return True

    def _draw(self):
        state = self.states[self.index]
        action = self.actions[self.index] if self.index < len(self.actions) else np.zeros(4)
        reward = self.rewards[self.index] if self.index < len(self.rewards) else 0.0
        done = bool(self.dones[self.index]) if self.index < len(self.dones) else False
        ship = _parse_ship(state)
        bodies = _parse_bodies(state)
        camera_center, zoom = self._camera(bodies, ship)

        self.screen.fill((7, 10, 18))
        self._draw_bodies(bodies, camera_center, zoom)
        self._draw_ship(ship, camera_center, zoom)
        self._draw_hud(ship, action, reward, done)

    def _draw_bodies(self, bodies, camera_center, zoom):
        for body in bodies:
            position = self._world_to_screen(body["position"], camera_center, zoom)
            radius = max(3, int(body["radius"] * zoom))
            color = (255, 196, 64) if body["is_sun"] else (120, 198, 255)
            if body["is_target"]:
                color = (123, 223, 124)
            elif body["is_source"]:
                color = (100, 198, 255)
            pygame.draw.circle(self.screen, color, position, radius)
            if body["is_target"]:
                pygame.draw.circle(self.screen, (255, 232, 128), position, radius + 4, 2)

    def _draw_ship(self, ship, camera_center, zoom):
        radius = max(7.0, min(18.0, 8.0 * zoom))
        position = ship["position"]
        angle = ship["angle"]
        up = np.array([-sin(angle), cos(angle)], dtype=np.float64)
        right = np.array([cos(angle), sin(angle)], dtype=np.float64)
        points = [
            position + up * radius * 1.6,
            position - up * radius * 1.0 + right * radius * 0.9,
            position - up * radius * 0.65,
            position - up * radius * 1.0 - right * radius * 0.9,
        ]
        screen_points = [self._world_to_screen(point, camera_center, zoom) for point in points]
        pygame.draw.polygon(self.screen, (235, 238, 245), screen_points)
        pygame.draw.polygon(self.screen, (25, 28, 36), screen_points, 2)

        center = self._world_to_screen(position, camera_center, zoom)
        velocity_tip = self._world_to_screen(position + ship["velocity"] * 0.8, camera_center, zoom)
        pygame.draw.line(self.screen, (255, 184, 96), center, velocity_tip, 2)

    def _draw_hud(self, ship, action, reward, done):
        lines = [
            f"frame: {self.index + 1} / {self.size}",
            f"time: {ship['elapsed_time']:.2f}s",
            f"reward: {float(reward):+.3f}",
            f"done: {done}",
            f"fuel: {ship['fuel']:.2f}",
            f"action: [{', '.join(f'{value:+.2f}' for value in action)}]",
            "Space pause/play, Left/Right step, R restart, Esc quit",
        ]
        if self.paused:
            lines.insert(1, "paused")

        y = 16
        for line in lines:
            surface = self.small_font.render(line, True, (232, 236, 246))
            self.screen.blit(surface, (16, y))
            y += 20

    def _camera(self, bodies, ship):
        positions = [body["position"] for body in bodies] + [ship["position"]]
        points = np.asarray(positions, dtype=np.float64)
        center = points.mean(axis=0)
        span = np.ptp(points, axis=0)
        span = max(float(span[0]), float(span[1]), 1.0)
        zoom = min(self.width, self.height) * 0.72 / span
        return center, zoom

    def _world_to_screen(self, world_position, camera_center, zoom):
        x = self.width // 2 + int((world_position[0] - camera_center[0]) * zoom)
        y = self.height // 2 - int((world_position[1] - camera_center[1]) * zoom)
        return x, y

    def _load_infos(self):
        info_path = None
        for candidate in self._info_path_candidates():
            if candidate.exists():
                info_path = candidate
                break
        if info_path is None:
            return []
        rows = []
        with info_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                rows.append(json.loads(line))
        return rows

    def _info_path_candidates(self):
        yield self.replay_path.parent / "infos.jsonl"
        if self.replay_path.parent.name == "npz":
            yield self.replay_path.parent.parent / "jsonl" / f"{self.replay_path.stem}.jsonl"


def run_replay_viewer(replay_path, width=960, height=720, fps=30):
    ReplayViewer(replay_path, width=width, height=height, fps=fps).run()


def _parse_ship(state):
    return {
        "elapsed_time": float(state[0]),
        "position": np.asarray(state[1:3], dtype=np.float64),
        "velocity": np.asarray(state[3:5], dtype=np.float64),
        "angle": float(state[9]),
        "angular_velocity": float(state[10]),
        "fuel": float(state[13]),
        "leg_contacts": np.asarray(state[19:21], dtype=np.float64),
    }


def _parse_bodies(state):
    body_values = state[SHIP_FEATURES:]
    body_count = len(body_values) // BODY_FEATURES
    bodies = []
    for index in range(body_count):
        offset = index * BODY_FEATURES
        chunk = body_values[offset : offset + BODY_FEATURES]
        bodies.append(
            {
                "position": np.asarray(chunk[0:2], dtype=np.float64),
                "velocity": np.asarray(chunk[2:4], dtype=np.float64),
                "radius": float(chunk[4]),
                "is_target": bool(chunk[8] > 0.5),
                "is_source": bool(chunk[9] > 0.5),
                "is_sun": bool(chunk[10] > 0.5),
            }
        )
    return bodies
