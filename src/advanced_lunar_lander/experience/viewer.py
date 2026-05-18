from dataclasses import dataclass
from pathlib import Path
from math import cos, sin
import json

import numpy as np
import pygame

from advanced_lunar_lander.sim.physics import ship_hull_local_points, ship_leg_local_segments


SHIP_FEATURES = 21
BODY_FEATURES = 11
DEFAULT_REPLAY_SHIP_RADIUS = 8.0
CAMERA_MODES = (
    ("orbits", "source/target full orbits"),
    ("mission", "source/target + ship"),
    ("ship", "ship follow"),
)
ZOOM_STEP = 1.15
SOURCE_COLOR = (100, 198, 255)
TARGET_COLOR = (123, 223, 124)
SUN_COLOR = (255, 196, 64)
PLANET_COLOR = (120, 198, 255)
SHIP_COLOR = (235, 238, 245)


@dataclass(frozen=True)
class ReplayShip:
    elapsed_time: float
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    angle: float
    angular_velocity: float
    angular_acceleration: float
    rotation_direction: float
    fuel: float
    current_mass: float
    local_velocity: np.ndarray
    local_acceleration: np.ndarray
    leg_contacts: np.ndarray


@dataclass(frozen=True)
class ReplayBody:
    position: np.ndarray
    velocity: np.ndarray
    radius: float
    gravity_parameter: float
    orbit_radius: float
    orbit_period: float
    is_target: bool
    is_source: bool
    is_sun: bool


@dataclass(frozen=True)
class ReplayFrame:
    ship: ReplayShip
    bodies: list[ReplayBody]
    action: np.ndarray
    applied_action: np.ndarray
    requested_action: np.ndarray | None
    reward: float
    done: bool
    status: str
    reason: str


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
        self.camera_mode = 0
        self.zoom_multiplier = 1.0
        self.info_rows = self._load_infos()
        self.info_by_step = self._index_infos(self.info_rows)
        self.star_field = self._make_star_field(width, height)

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
                elif event.type == pygame.MOUSEWHEEL:
                    self._adjust_zoom(event.y)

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
        elif event.key in (pygame.K_1, pygame.K_KP1):
            self.camera_mode = 0
        elif event.key in (pygame.K_2, pygame.K_KP2):
            self.camera_mode = 1
        elif event.key in (pygame.K_3, pygame.K_KP3):
            self.camera_mode = 2
        elif event.key == pygame.K_TAB:
            self.camera_mode = (self.camera_mode + 1) % len(CAMERA_MODES)
        elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self._adjust_zoom(1)
        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self._adjust_zoom(-1)
        elif event.key in (pygame.K_0, pygame.K_KP0):
            self.zoom_multiplier = 1.0
        return True

    def _adjust_zoom(self, direction):
        if direction > 0:
            self.zoom_multiplier *= ZOOM_STEP
        elif direction < 0:
            self.zoom_multiplier /= ZOOM_STEP
        self.zoom_multiplier = float(np.clip(self.zoom_multiplier, 0.08, 30.0))

    def _draw(self):
        frame = self._frame(self.index)
        camera_center, zoom = self._camera(frame)
        world_rect = pygame.Rect(0, 0, self.width, self.height)

        self.screen.fill((7, 10, 18))
        self._draw_star_field(world_rect)
        self._draw_orbits(frame.bodies, world_rect, camera_center, zoom)
        self._draw_bodies(frame.bodies, world_rect, camera_center, zoom)
        self._draw_prediction_guides(frame, world_rect, camera_center, zoom)
        self._draw_ship(frame, world_rect, camera_center, zoom, emphasize_marker=True)
        self._draw_ship_focus_inset(frame, world_rect)
        self._draw_mission_minimap(frame, world_rect)
        self._draw_hud(frame, world_rect)

    def _frame(self, index):
        state = self.states[index]
        action = self.actions[index] if index < len(self.actions) else np.zeros(4, dtype=np.float32)
        reward = self.rewards[index] if index < len(self.rewards) else 0.0
        done = bool(self.dones[index]) if index < len(self.dones) else False
        info_record = self.info_by_step.get(index, {})
        info = info_record.get("info", {}) if isinstance(info_record, dict) else {}
        if not isinstance(info, dict):
            info = {}

        requested_action = _optional_array(info.get("requested_action"))
        applied_action = _optional_array(info.get("applied_action"))
        if applied_action is None:
            applied_action = np.asarray(action, dtype=np.float64)

        return ReplayFrame(
            ship=_parse_ship(state),
            bodies=_parse_bodies(state),
            action=np.asarray(action, dtype=np.float64),
            applied_action=applied_action,
            requested_action=requested_action,
            reward=float(reward),
            done=done,
            status=str(info.get("status", "") or ("done" if done else "replay")),
            reason=str(info.get("reason", "") or ""),
        )

    def _draw_star_field(self, world_rect):
        for x, y, color in self.star_field:
            if world_rect.collidepoint(x, y):
                self.screen.fill(color, pygame.Rect(x, y, 2, 2))

    def _draw_orbits(self, bodies, world_rect, camera_center, zoom):
        origin = self._world_to_screen(np.zeros(2, dtype=np.float64), camera_center, world_rect, zoom)
        for body in bodies:
            if body.orbit_radius <= 1e-6:
                continue
            radius = int(max(2.0, body.orbit_radius * zoom))
            color = (48, 57, 82)
            width = 1
            if body.is_source:
                color = (86, 164, 230)
                width = 2
            if body.is_target:
                color = (104, 213, 112)
                width = 2
            pygame.draw.circle(self.screen, color, origin, radius, width)

    def _draw_bodies(self, bodies, world_rect, camera_center, zoom):
        for body in bodies:
            position = self._world_to_screen(body.position, camera_center, world_rect, zoom)
            radius = max(3, int(body.radius * zoom))
            pygame.draw.circle(self.screen, _body_color(body), position, radius)
            if body.is_source:
                pygame.draw.circle(self.screen, (160, 206, 255), position, radius + 4, 1)
            if body.is_target:
                pygame.draw.circle(self.screen, (178, 255, 174), position, radius + 5, 2)

    def _draw_ship(self, frame, world_rect, camera_center, zoom, emphasize_marker=False):
        hull_points = self._ship_hull_points(frame.ship, camera_center, world_rect, zoom)
        pygame.draw.polygon(self.screen, SHIP_COLOR, hull_points)
        pygame.draw.polygon(self.screen, (25, 28, 36), hull_points, 2)

        ship_center = self._world_to_screen(frame.ship.position, camera_center, world_rect, zoom)
        if emphasize_marker and DEFAULT_REPLAY_SHIP_RADIUS * zoom < 4.5:
            marker_radius = max(8, int(12 * min(1.8, 0.35 / max(zoom, 0.001))))
            up = _ship_up(frame.ship)
            pygame.draw.circle(self.screen, (242, 246, 255), ship_center, marker_radius, 1)
            nose = (
                ship_center[0] + int(up[0] * marker_radius),
                ship_center[1] - int(up[1] * marker_radius),
            )
            pygame.draw.line(self.screen, (255, 188, 110), ship_center, nose, 2)

        self._draw_ship_legs(frame, world_rect, camera_center, zoom)
        self._draw_thruster_plumes(frame, world_rect, camera_center, zoom)

    def _draw_ship_legs(self, frame, world_rect, camera_center, zoom):
        for index, (anchor, tip) in enumerate(ship_leg_local_segments(DEFAULT_REPLAY_SHIP_RADIUS)):
            contact = index < len(frame.ship.leg_contacts) and frame.ship.leg_contacts[index] > 0.5
            color = (123, 245, 144) if contact else (200, 200, 215)
            start = self._ship_local_to_screen(frame.ship, anchor, camera_center, world_rect, zoom)
            end = self._ship_local_to_screen(frame.ship, tip, camera_center, world_rect, zoom)
            width = max(2, int(DEFAULT_REPLAY_SHIP_RADIUS * zoom * 0.22))
            pygame.draw.line(self.screen, color, start, end, width)
            pygame.draw.circle(self.screen, color, end, max(2, width))

    def _draw_thruster_plumes(self, frame, world_rect, camera_center, zoom):
        action = frame.applied_action
        if len(action) < 4:
            action = np.pad(action, (0, 4 - len(action)))

        ship = frame.ship
        up = _ship_up(ship)
        right = _ship_right(ship)
        radius = DEFAULT_REPLAY_SHIP_RADIUS
        if action[0] > 0.05:
            plume_center = ship.position - up * (radius * 1.1)
            tail = plume_center - up * (radius * (1.5 + action[0] * 1.6))
            self._draw_plume_line(plume_center, tail, camera_center, world_rect, zoom, (255, 160, 96), 4)
        elif action[0] < -0.05:
            plume_center = ship.position + up * (radius * 1.15)
            tail = plume_center + up * (radius * (1.2 + abs(action[0]) * 1.4))
            self._draw_plume_line(plume_center, tail, camera_center, world_rect, zoom, (149, 218, 255), 3)

        if abs(action[1]) > 0.05:
            direction = -right * np.sign(action[1])
            origin = ship.position + direction * (radius * 0.95)
            tail = origin + direction * radius * (0.9 + abs(action[1]))
            self._draw_plume_line(origin, tail, camera_center, world_rect, zoom, (255, 140, 118), 2)

        if abs(action[2]) > 0.05:
            direction = right * np.sign(action[2])
            origin = ship.position + up * (radius * 0.4) + direction * (radius * 0.9)
            tail = origin + direction * radius * (0.8 + abs(action[2]))
            self._draw_plume_line(origin, tail, camera_center, world_rect, zoom, (255, 186, 112), 2)

    def _draw_plume_line(self, start, end, camera_center, world_rect, zoom, color, width):
        pygame.draw.line(
            self.screen,
            color,
            self._world_to_screen(start, camera_center, world_rect, zoom),
            self._world_to_screen(end, camera_center, world_rect, zoom),
            width,
        )

    def _draw_ship_focus_inset(self, frame, world_rect):
        inset_width = min(360, max(280, int(world_rect.width * 0.34)))
        inset_height = min(260, max(210, int(inset_width * 0.72)))
        inset_rect = pygame.Rect(
            world_rect.right - inset_width - 18,
            world_rect.bottom - inset_height - 18,
            inset_width,
            inset_height,
        )
        if inset_rect.left < world_rect.left + 18:
            return

        pygame.draw.rect(self.screen, (11, 16, 28), inset_rect, border_radius=14)
        pygame.draw.rect(self.screen, (83, 104, 148), inset_rect, 2, border_radius=14)
        inner_rect = inset_rect.inflate(-16, -16)
        pygame.draw.rect(self.screen, (8, 13, 24), inner_rect, border_radius=10)

        local_zoom = min(8.0, max(3.0, self.zoom_multiplier * 3.0))
        previous_clip = self.screen.get_clip()
        self.screen.set_clip(inner_rect)
        self._draw_focus_grid(inner_rect)
        self._draw_bodies(frame.bodies, inner_rect, frame.ship.position, local_zoom)
        self._draw_ship(frame, inner_rect, frame.ship.position, local_zoom, emphasize_marker=False)
        self._draw_force_vectors(frame, inner_rect)
        self._draw_rotation_indicator(frame, inner_rect)
        self.screen.set_clip(previous_clip)

        label = self.small_font.render("SHIP FOCUS", True, (240, 243, 247))
        self.screen.blit(label, (inset_rect.right - label.get_width() - 14, inset_rect.top + 10))
        sublabel = self.small_font.render(f"x{local_zoom:.1f} follow view", True, (171, 182, 207))
        self.screen.blit(sublabel, (inset_rect.right - sublabel.get_width() - 14, inset_rect.top + 28))

    def _draw_focus_grid(self, rect):
        center = rect.center
        pygame.draw.line(self.screen, (28, 40, 68), (rect.left, center[1]), (rect.right, center[1]), 1)
        pygame.draw.line(self.screen, (28, 40, 68), (center[0], rect.top), (center[0], rect.bottom), 1)
        pygame.draw.circle(self.screen, (34, 48, 78), center, min(rect.width, rect.height) // 4, 1)

    def _draw_force_vectors(self, frame, rect):
        entries = [
            ("VEL", "|v|", frame.ship.velocity, (255, 184, 96), np.array([-32.0, 24.0], dtype=np.float64)),
            ("ACC", "|a|", frame.ship.acceleration, (116, 190, 255), np.array([32.0, 24.0], dtype=np.float64)),
        ]
        max_arrow_length = min(rect.width, rect.height) * 0.24
        ship_center = np.array(rect.center, dtype=np.float64)
        for label, magnitude_label, vector, color, origin_offset in entries:
            origin = ship_center + origin_offset
            magnitude = float(np.linalg.norm(vector))
            if magnitude > 1e-6:
                direction = vector / magnitude
                arrow_length = min(max_arrow_length, max(8.0, magnitude * 0.08))
                screen_delta = np.array([direction[0], -direction[1]], dtype=np.float64) * arrow_length
                tip = origin + screen_delta
            else:
                tip = origin
            self._draw_arrow(origin, tip, color, width=3)
            text = self.small_font.render(f"{label} {magnitude_label} {magnitude:5.2f}", True, color)
            self.screen.blit(text, (int(origin[0] + 5), int(origin[1] - 7)))

        speed_text = self.small_font.render(f"speed |v| {np.linalg.norm(frame.ship.velocity):6.2f}", True, (246, 225, 177))
        self.screen.blit(speed_text, (rect.left + 12, rect.bottom - 44))

    def _draw_rotation_indicator(self, frame, rect):
        turn = float(frame.applied_action[3]) if len(frame.applied_action) >= 4 else frame.ship.rotation_direction
        if abs(turn) <= 0.05:
            return
        center = np.array(rect.center, dtype=np.float64)
        radius = min(rect.width, rect.height) * 0.22
        if turn > 0.0:
            path = _screen_arc_points(center, radius, np.deg2rad(-30.0), np.deg2rad(210.0), 36)
        else:
            path = _screen_arc_points(center, radius, np.deg2rad(210.0), np.deg2rad(-30.0), 36)
        color = (255, 184, 96)
        pygame.draw.lines(self.screen, color, False, [tuple(point.astype(int)) for point in path], 3)
        self._draw_arrow_head(path[-2], path[-1], color)

    def _draw_mission_minimap(self, frame, world_rect):
        mission_bodies = _mission_bodies(frame.bodies)
        if not mission_bodies:
            return

        map_size = min(260, max(210, int(world_rect.width * 0.22)))
        focus_width = min(360, max(280, int(world_rect.width * 0.34)))
        bottom_reserved = min(260, max(210, int(focus_width * 0.72))) + 36
        top = world_rect.top + 190
        available_height = world_rect.bottom - bottom_reserved - top
        if available_height < 160:
            return
        map_size = min(map_size, available_height)
        map_rect = pygame.Rect(world_rect.right - map_size - 18, top, map_size, map_size)
        if map_rect.left < world_rect.left + 18:
            return

        pygame.draw.rect(self.screen, (10, 15, 26), map_rect, border_radius=12)
        pygame.draw.rect(self.screen, (72, 90, 128), map_rect, 2, border_radius=12)
        inner_rect = map_rect.inflate(-18, -18)

        sun_radius = max((body.radius for body in frame.bodies if body.is_sun), default=0.0)
        required_radius = max([body.orbit_radius for body in mission_bodies] + [1.0])
        required_radius += max([body.radius for body in mission_bodies] + [sun_radius])
        scale = min(inner_rect.width, inner_rect.height) * 0.48 / required_radius
        center = np.array(inner_rect.center, dtype=np.float64)

        previous_clip = self.screen.get_clip()
        self.screen.set_clip(inner_rect)
        pygame.draw.rect(self.screen, (7, 11, 20), inner_rect)
        orbit_center = tuple(center.astype(int))
        for body in mission_bodies:
            radius = max(2, int(body.orbit_radius * scale))
            pygame.draw.circle(self.screen, _body_color(body), orbit_center, radius, 1)
        for body in frame.bodies:
            if body.is_sun:
                pygame.draw.circle(self.screen, _body_color(body), orbit_center, max(3, int(body.radius * scale)))
                continue
            if not (body.is_source or body.is_target):
                continue
            position = _minimap_point(body.position, center, scale)
            if not inner_rect.collidepoint(position):
                continue
            body_radius = max(3, int(body.radius * scale))
            pygame.draw.circle(self.screen, _body_color(body), position, body_radius)
            if body.is_source:
                pygame.draw.circle(self.screen, (160, 206, 255), position, body_radius + 4, 1)
            if body.is_target:
                pygame.draw.circle(self.screen, (178, 255, 174), position, body_radius + 4, 2)

        ship_position = _minimap_point(frame.ship.position, center, scale)
        if inner_rect.collidepoint(ship_position):
            curve_points = self._prediction_curve_points(
                ship_position,
                frame.ship.velocity,
                frame.ship.acceleration,
                scale,
                inner_rect,
                max_fraction=0.42,
            )
            guide_length = self._guide_endpoint_length(ship_position, curve_points)
            self._draw_velocity_guide(inner_rect, ship_position, frame.ship.velocity, guide_length, (96, 178, 255))
            if len(curve_points) >= 2:
                pygame.draw.lines(self.screen, (255, 184, 96), False, curve_points, 2)
            pygame.draw.circle(self.screen, (242, 246, 255), ship_position, 4)
            pygame.draw.circle(self.screen, (255, 188, 110), ship_position, 7, 1)
        self.screen.set_clip(previous_clip)

        label = self.small_font.render("MINIMAP", True, (236, 240, 248))
        self.screen.blit(label, (map_rect.left + 12, map_rect.top + 8))
        route = self.small_font.render("source -> target", True, (181, 191, 213))
        self.screen.blit(route, (map_rect.left + 12, map_rect.top + 26))

    def _draw_prediction_guides(self, frame, world_rect, camera_center, zoom):
        origin = self._world_to_screen(frame.ship.position, camera_center, world_rect, zoom)
        if not world_rect.collidepoint(origin):
            return
        curve_points = self._prediction_curve_points(
            origin,
            frame.ship.velocity,
            frame.ship.acceleration,
            zoom,
            world_rect,
            max_fraction=0.38,
        )
        guide_length = self._guide_endpoint_length(origin, curve_points)
        previous_clip = self.screen.get_clip()
        self.screen.set_clip(world_rect)
        self._draw_velocity_guide(world_rect, origin, frame.ship.velocity, guide_length, (96, 178, 255))
        if len(curve_points) >= 2:
            pygame.draw.lines(self.screen, (255, 184, 96), False, curve_points, 2)
        self.screen.set_clip(previous_clip)

    def _prediction_curve_points(self, origin, velocity, acceleration, scale, clip_rect, max_fraction):
        points = [origin]
        max_length = min(clip_rect.width, clip_rect.height) * max_fraction
        for time_value in np.linspace(0.25, 5.5, 24):
            displacement = velocity * time_value + 0.5 * acceleration * time_value * time_value
            screen_offset = np.array([displacement[0], -displacement[1]], dtype=np.float64) * scale
            if float(np.linalg.norm(screen_offset)) > max_length:
                break
            point = (int(origin[0] + screen_offset[0]), int(origin[1] + screen_offset[1]))
            if not clip_rect.collidepoint(point):
                break
            points.append(point)
        return points

    def _guide_endpoint_length(self, origin, points):
        if len(points) < 2:
            return 0.0
        offset = np.array(points[-1], dtype=np.float64) - np.array(origin, dtype=np.float64)
        return float(np.linalg.norm(offset))

    def _draw_velocity_guide(self, clip_rect, origin, velocity, length, color):
        if length < 1e-6:
            return
        direction = np.array([velocity[0], -velocity[1]], dtype=np.float64)
        direction_length = float(np.linalg.norm(direction))
        if direction_length < 1e-6:
            return
        direction /= direction_length
        end = (int(origin[0] + direction[0] * length), int(origin[1] + direction[1] * length))
        if not clip_rect.collidepoint(end):
            end = self._clip_line_endpoint(origin, end, clip_rect)
        pygame.draw.line(self.screen, color, origin, end, 2)

    def _clip_line_endpoint(self, origin, end, clip_rect):
        origin_vector = np.array(origin, dtype=np.float64)
        delta = np.array(end, dtype=np.float64) - origin_vector
        scale = 1.0
        if abs(delta[0]) > 1e-6:
            if end[0] < clip_rect.left:
                scale = min(scale, (clip_rect.left - origin[0]) / delta[0])
            elif end[0] >= clip_rect.right:
                scale = min(scale, (clip_rect.right - 1 - origin[0]) / delta[0])
        if abs(delta[1]) > 1e-6:
            if end[1] < clip_rect.top:
                scale = min(scale, (clip_rect.top - origin[1]) / delta[1])
            elif end[1] >= clip_rect.bottom:
                scale = min(scale, (clip_rect.bottom - 1 - origin[1]) / delta[1])
        clipped = origin_vector + delta * max(0.0, min(1.0, scale))
        return (int(clipped[0]), int(clipped[1]))

    def _draw_hud(self, frame, world_rect):
        mode_key, mode_label = CAMERA_MODES[self.camera_mode]
        ship = frame.ship
        speed = float(np.linalg.norm(ship.velocity))
        accel_mag = float(np.linalg.norm(ship.acceleration))
        target_distance = _target_surface_distance(frame)
        requested = frame.requested_action if frame.requested_action is not None else frame.action
        applied = frame.applied_action
        lines = [
            "scenario: replay",
            f"status: {frame.status}",
            "mission: source -> target",
            f"frame: {self.index + 1} / {self.size}",
            f"camera: {self.camera_mode + 1} {mode_label} ({mode_key}), zoom x{self.zoom_multiplier:.2f}",
            f"time: {ship.elapsed_time:7.2f}s",
            f"velocity x/y: {ship.velocity[0]:+7.2f}, {ship.velocity[1]:+7.2f}",
            f"speed: {speed:7.2f}",
            f"accel x/y: {ship.acceleration[0]:+7.2f}, {ship.acceleration[1]:+7.2f}",
            f"accel mag: {accel_mag:7.2f}",
            f"angular velocity: {ship.angular_velocity:+7.3f}",
            f"angular accel: {ship.angular_acceleration:+7.3f}",
            f"fuel: {ship.fuel:7.2f}",
            f"leg contact: {int(ship.leg_contacts[0])}, {int(ship.leg_contacts[1])}",
            f"target surface dist: {target_distance:7.2f}",
            f"reward: {frame.reward:+.3f}",
            f"done: {frame.done}",
            f"requested: [{', '.join(f'{value:+.1f}' for value in requested)}]",
            f"applied:   [{', '.join(f'{value:+.1f}' for value in applied)}]",
        ]
        if self.paused:
            lines.insert(1, "paused")
        if frame.reason:
            lines.append(f"reason: {frame.reason}")

        y = 18
        for line in lines:
            text = self.font.render(line, True, (238, 240, 247))
            self.screen.blit(text, (18, y))
            y += 24

        controls = [
            "1/2/3 camera, Tab cycle, +/- or wheel zoom, 0 reset zoom",
            "Space pause/play, Left/Right step, R restart, Esc quit",
        ]
        y = world_rect.height - 48
        for line in controls:
            text = self.small_font.render(line, True, (197, 203, 220))
            self.screen.blit(text, (18, y))
            y += 18

    def _camera(self, frame):
        mode_key, _ = CAMERA_MODES[self.camera_mode]
        if mode_key == "orbits":
            center, zoom = self._orbit_camera(frame.bodies)
        elif mode_key == "mission":
            center, zoom = self._mission_camera(frame.bodies, frame.ship)
        else:
            center, zoom = self._ship_camera(frame.bodies, frame.ship)
        return center, zoom * self.zoom_multiplier

    def _orbit_camera(self, bodies):
        mission_bodies = _mission_bodies(bodies)
        if not mission_bodies:
            mission_bodies = bodies

        min_point = np.array([np.inf, np.inf], dtype=np.float64)
        max_point = np.array([-np.inf, -np.inf], dtype=np.float64)
        included_orbit = False
        for body in mission_bodies:
            radius = body.orbit_radius + body.radius
            if body.orbit_radius > 1e-6:
                included_orbit = True
                min_point = np.minimum(min_point, np.array([-radius, -radius], dtype=np.float64))
                max_point = np.maximum(max_point, np.array([radius, radius], dtype=np.float64))
            else:
                min_point, max_point = _include_circle(min_point, max_point, body.position, body.radius)

        for body in bodies:
            if body.is_sun:
                min_point, max_point = _include_circle(min_point, max_point, body.position, body.radius)

        if not included_orbit and not np.isfinite(min_point).all():
            return self._mission_camera(bodies, _fallback_ship())
        return self._fit_bounds(min_point, max_point, padding=1.16)

    def _mission_camera(self, bodies, ship):
        mission_bodies = _mission_bodies(bodies)
        if not mission_bodies:
            mission_bodies = bodies

        min_point = np.array(ship.position, dtype=np.float64)
        max_point = np.array(ship.position, dtype=np.float64)
        for body in mission_bodies:
            min_point, max_point = _include_circle(min_point, max_point, body.position, body.radius)
        min_point, max_point = _include_circle(min_point, max_point, ship.position, DEFAULT_REPLAY_SHIP_RADIUS * 4.0)
        return self._fit_bounds(min_point, max_point, padding=1.28)

    def _ship_camera(self, bodies, ship):
        mission_bodies = _mission_bodies(bodies)
        if mission_bodies:
            reference_radius = min(body.radius for body in mission_bodies)
        else:
            reference_radius = 20.0
        span = max(reference_radius * 10.0, 180.0)
        zoom = min(self.width, self.height) * 0.78 / span
        return ship.position, zoom

    def _fit_bounds(self, min_point, max_point, padding):
        min_point = np.asarray(min_point, dtype=np.float64)
        max_point = np.asarray(max_point, dtype=np.float64)
        if not np.isfinite(min_point).all() or not np.isfinite(max_point).all():
            return np.zeros(2, dtype=np.float64), 1.0

        center = (min_point + max_point) * 0.5
        span = np.maximum(max_point - min_point, 1.0) * padding
        zoom_x = self.width * 0.88 / span[0]
        zoom_y = self.height * 0.82 / span[1]
        zoom = max(min(zoom_x, zoom_y), 1e-6)
        return center, zoom

    def _ship_hull_points(self, ship, camera_center, world_rect, zoom):
        local_points = ship_hull_local_points(DEFAULT_REPLAY_SHIP_RADIUS)
        return [self._ship_local_to_screen(ship, point, camera_center, world_rect, zoom) for point in local_points]

    def _ship_local_to_screen(self, ship, local_point, camera_center, world_rect, zoom):
        return self._world_to_screen(_ship_local_to_world(ship, local_point), camera_center, world_rect, zoom)

    def _world_to_screen(self, world_position, camera_center, world_rect, zoom):
        x = world_rect.centerx + int((world_position[0] - camera_center[0]) * zoom)
        y = world_rect.centery - int((world_position[1] - camera_center[1]) * zoom)
        return x, y

    def _draw_arrow(self, origin, tip, color, width=2):
        start = tuple(origin.astype(int))
        end = tuple(tip.astype(int))
        pygame.draw.line(self.screen, color, start, end, width)
        self._draw_arrow_head(origin, tip, color)

    def _draw_arrow_head(self, origin, tip, color):
        delta = tip - origin
        length = float(np.linalg.norm(delta))
        if length <= 1.0:
            return
        direction = delta / length
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        head_size = min(10.0, max(6.0, length * 0.18))
        base = tip - direction * head_size
        left = base + normal * head_size * 0.45
        right = base - normal * head_size * 0.45
        pygame.draw.polygon(self.screen, color, [tuple(tip.astype(int)), tuple(left.astype(int)), tuple(right.astype(int))])

    def _make_star_field(self, width, height):
        rng = np.random.default_rng(20260518)
        stars = []
        for _ in range(max(80, int(width * height / 9500))):
            shade = int(rng.integers(95, 190))
            stars.append((int(rng.integers(0, width)), int(rng.integers(0, height)), (shade, shade + 5, min(255, shade + 18))))
        return stars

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

    def _index_infos(self, rows):
        indexed = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                step = int(row.get("step"))
            except (TypeError, ValueError):
                continue
            if step >= 0:
                indexed[step] = row
        return indexed


def run_replay_viewer(replay_path, width=960, height=720, fps=30):
    ReplayViewer(replay_path, width=width, height=height, fps=fps).run()


def _parse_ship(state):
    return ReplayShip(
        elapsed_time=float(state[0]),
        position=np.asarray(state[1:3], dtype=np.float64),
        velocity=np.asarray(state[3:5], dtype=np.float64),
        acceleration=np.asarray(state[5:7], dtype=np.float64),
        angle=float(state[9]),
        angular_velocity=float(state[10]),
        angular_acceleration=float(state[11]),
        rotation_direction=float(state[12]),
        fuel=float(state[13]),
        current_mass=float(state[14]),
        local_velocity=np.asarray(state[15:17], dtype=np.float64),
        local_acceleration=np.asarray(state[17:19], dtype=np.float64),
        leg_contacts=np.asarray(state[19:21], dtype=np.float64),
    )


def _parse_bodies(state):
    body_values = state[SHIP_FEATURES:]
    body_count = len(body_values) // BODY_FEATURES
    bodies = []
    for index in range(body_count):
        offset = index * BODY_FEATURES
        chunk = body_values[offset : offset + BODY_FEATURES]
        bodies.append(
            ReplayBody(
                position=np.asarray(chunk[0:2], dtype=np.float64),
                velocity=np.asarray(chunk[2:4], dtype=np.float64),
                radius=float(chunk[4]),
                gravity_parameter=float(chunk[5]),
                orbit_radius=float(chunk[6]),
                orbit_period=float(chunk[7]),
                is_target=bool(chunk[8] > 0.5),
                is_source=bool(chunk[9] > 0.5),
                is_sun=bool(chunk[10] > 0.5),
            )
        )
    return bodies


def _optional_array(value):
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    return array.reshape(-1)


def _mission_bodies(bodies):
    return [body for body in bodies if body.is_source or body.is_target]


def _body_color(body):
    if body.is_sun:
        return SUN_COLOR
    if body.is_target:
        return TARGET_COLOR
    if body.is_source:
        return SOURCE_COLOR
    return PLANET_COLOR


def _include_circle(min_point, max_point, center, radius):
    center = np.asarray(center, dtype=np.float64)
    radius = max(float(radius), 0.0)
    min_point = np.minimum(min_point, center - radius)
    max_point = np.maximum(max_point, center + radius)
    return min_point, max_point


def _ship_right(ship):
    return np.array([cos(ship.angle), sin(ship.angle)], dtype=np.float64)


def _ship_up(ship):
    return np.array([-sin(ship.angle), cos(ship.angle)], dtype=np.float64)


def _ship_local_to_world(ship, local_point):
    return ship.position + _ship_right(ship) * local_point[0] + _ship_up(ship) * local_point[1]


def _screen_arc_points(center, radius, start_angle, end_angle, steps):
    angles = np.linspace(start_angle, end_angle, steps)
    return [
        np.array([center[0] + radius * cos(angle), center[1] - radius * sin(angle)], dtype=np.float64)
        for angle in angles
    ]


def _minimap_point(world_position, center, scale):
    return (
        int(center[0] + world_position[0] * scale),
        int(center[1] - world_position[1] * scale),
    )


def _target_surface_distance(frame):
    target = next((body for body in frame.bodies if body.is_target), None)
    if target is None:
        return 0.0
    distance = float(np.linalg.norm(frame.ship.position - target.position))
    return distance - target.radius - DEFAULT_REPLAY_SHIP_RADIUS


def _fallback_ship():
    return ReplayShip(
        elapsed_time=0.0,
        position=np.zeros(2, dtype=np.float64),
        velocity=np.zeros(2, dtype=np.float64),
        acceleration=np.zeros(2, dtype=np.float64),
        angle=0.0,
        angular_velocity=0.0,
        angular_acceleration=0.0,
        rotation_direction=0.0,
        fuel=0.0,
        current_mass=0.0,
        local_velocity=np.zeros(2, dtype=np.float64),
        local_acceleration=np.zeros(2, dtype=np.float64),
        leg_contacts=np.zeros(2, dtype=np.float64),
    )
