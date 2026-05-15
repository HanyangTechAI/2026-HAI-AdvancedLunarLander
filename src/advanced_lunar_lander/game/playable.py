"""Interactive pygame sandbox for manual playtesting and optional tuning.

The same renderer supports two entry styles:

- pure play mode, where the team only flies the current scenario
- tuning mode, where the right-side panel exposes live scenario parameters

The HUD still mirrors the same state concepts used by the RL environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, floor, log10, sin
from pathlib import Path
from typing import Callable

import numpy as np
import pygame

from advanced_lunar_lander.config import load_scenario, save_scenario
from advanced_lunar_lander.envs import AdvancedLunarLanderEnv
from advanced_lunar_lander.experience import ExperienceRecorder, ReplayBuffer
from advanced_lunar_lander.sim.physics import ship_hull_local_points


@dataclass(slots=True)
class TunableParameter:
    """Small adapter object that makes a scenario field editable from the UI."""

    label: str
    display_label: str
    getter: Callable[[], float]
    setter: Callable[[float], None]
    step: float
    minimum: float | None = None
    maximum: float | None = None
    formatter: Callable[[float], str] | None = None

    def value(self) -> float:
        return float(self.getter())

    def apply_delta(self, delta: float) -> None:
        next_value = self.value() + delta
        if self.minimum is not None:
            next_value = max(self.minimum, next_value)
        if self.maximum is not None:
            next_value = min(self.maximum, next_value)
        self.setter(next_value)

    def nudge_step(self) -> float:
        """Return the smallest practical single-tap adjustment unit for the parameter."""
        magnitude = abs(self.step)
        if magnitude <= 0.0:
            return 0.0
        return 10.0 ** floor(log10(magnitude))

    def display_value(self) -> str:
        if self.formatter is not None:
            return self.formatter(self.value())
        return f"{self.value():.3f}"


@dataclass(slots=True)
class EngineParticle:
    """Short-lived visual particle used for thruster and exhaust feedback."""

    position: np.ndarray
    velocity: np.ndarray
    ttl: float
    max_ttl: float
    size: float
    color: tuple[int, int, int]


KEY_SCANCODES: dict[int, int] = {
    pygame.K_ESCAPE: pygame.KSCAN_ESCAPE,
    pygame.K_r: pygame.KSCAN_R,
    pygame.K_p: pygame.KSCAN_P,
    pygame.K_t: pygame.KSCAN_T,
    pygame.K_F5: pygame.KSCAN_F5,
    pygame.K_F6: pygame.KSCAN_F6,
    pygame.K_1: pygame.KSCAN_1,
    pygame.K_2: pygame.KSCAN_2,
    pygame.K_3: pygame.KSCAN_3,
    pygame.K_z: pygame.KSCAN_Z,
    pygame.K_x: pygame.KSCAN_X,
    pygame.K_UP: pygame.KSCAN_UP,
    pygame.K_DOWN: pygame.KSCAN_DOWN,
    pygame.K_LEFT: pygame.KSCAN_LEFT,
    pygame.K_RIGHT: pygame.KSCAN_RIGHT,
    pygame.K_LSHIFT: pygame.KSCAN_LSHIFT,
    pygame.K_RSHIFT: pygame.KSCAN_RSHIFT,
    pygame.K_w: pygame.KSCAN_W,
    pygame.K_a: pygame.KSCAN_A,
    pygame.K_s: pygame.KSCAN_S,
    pygame.K_d: pygame.KSCAN_D,
    pygame.K_q: pygame.KSCAN_Q,
    pygame.K_e: pygame.KSCAN_E,
    pygame.K_j: pygame.KSCAN_J,
    pygame.K_l: pygame.KSCAN_L,
}


class SandboxGame:
    """Own the pygame window, input loop, rendering, and optional tuning controls."""

    def __init__(
        self,
        config_path: Path,
        width: int,
        height: int,
        control_scheme: str = "qe",
        tuning_enabled: bool = False,
        record_path: Path | None = None,
        record_buffer_size: int = 100000,
        record_info: bool = True,
        record_frames: bool = False,
        record_frame_stride: int = 1,
    ):
        """Create a new interactive sandbox session."""
        pygame.init()
        pygame.display.set_caption("Advanced Lunar Lander Sandbox")
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()
        self.font = self._load_font(18)
        self.small_font = self._load_font(14)
        self.width = width
        self.height = height
        self.control_scheme = control_scheme.lower()
        if self.control_scheme not in {"qe", "jl"}:
            raise ValueError("control_scheme must be 'qe' or 'jl'")
        self.tuning_enabled = tuning_enabled
        self.config_path = config_path
        self.record_path = record_path
        self.record_buffer_size = record_buffer_size
        self.record_frames = record_frames
        self.scenario = load_scenario(config_path)
        self._apply_control_scheme_rotation_mode()
        self._rebuild_env()
        self.recorder = None
        if self.record_path is not None:
            buffer = ReplayBuffer(
                max_size=self.record_buffer_size,
                state_dim=self.current_observation.shape[0],
                action_dim=self.env.action_space.shape[0],
            )
            self.recorder = ExperienceRecorder(
                buffer,
                save_dir=self.record_path,
                save_info=record_info,
                save_frames=record_frames,
                frame_stride=record_frame_stride,
            )
            self.recorder.reset(self.current_observation, self.current_info)
        self.tunable_params = self._build_tunable_params()
        self.selected_param = 0
        self.paused = False
        self.show_panel = tuning_enabled
        self.camera_mode = "ship"
        self.zoom = 1.5
        self.focus_zoom = 3.6
        self.message = self._control_message()
        self.message_timer = 6.0
        self.star_field = self._build_star_field(180)
        self.rng = np.random.default_rng(7)
        self.held_keys: set[int] = set()
        self.held_scancodes: set[int] = set()
        self.engine_particles: list[EngineParticle] = []
        self.last_requested_action = np.zeros(4, dtype=np.float64)
        self.last_applied_action = np.zeros(4, dtype=np.float64)
        self.current_fps = 0.0
        self._panel_adjust_direction = 0
        self._panel_adjust_hold_time = 0.0
        self._panel_adjust_accumulator = 0.0
        self._panel_dirty = False
        self._panel_dirty_label = ""
        self._panel_select_direction = 0
        self._panel_select_hold_time = 0.0
        self._panel_select_accumulator = 0.0

    def run(self) -> None:
        """Run the main pygame event and simulation loop until the window closes."""
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            self.current_fps = self.clock.get_fps()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    self.held_keys.add(event.key)
                    scancode = getattr(event, "scancode", None)
                    if scancode is not None:
                        self.held_scancodes.add(scancode)
                    running = self._handle_keydown(event)
                elif event.type == pygame.KEYUP:
                    self.held_keys.discard(event.key)
                    scancode = getattr(event, "scancode", None)
                    if scancode is not None:
                        self.held_scancodes.discard(scancode)
                    self._handle_keyup(event)
                elif hasattr(pygame, "WINDOWFOCUSLOST") and event.type == pygame.WINDOWFOCUSLOST:
                    self._commit_panel_adjustments()
                    self.held_keys.clear()
                    self.held_scancodes.clear()
                    self._reset_panel_adjust_repeat()
                    self._reset_panel_select_repeat()
            if not running:
                break

            self._update_panel_adjustment(dt)
            self._update_panel_selection(dt)

            requested_action = self._current_action()
            applied_action = np.zeros(4, dtype=np.float64)
            record_payload = None
            if not self.paused and not (self.result.terminated or self.result.truncated):
                next_observation, reward, terminated, truncated, info = self.env.step(requested_action)
                self._sync_from_env()
                applied_action = self.result.ship.last_action.copy()
                if self.recorder is not None:
                    info = dict(info)
                    info["requested_action"] = requested_action.copy()
                    info["applied_action"] = applied_action.copy()
                    record_payload = (requested_action.copy(), next_observation, reward, terminated, truncated, info)
                self.current_observation = next_observation
                self.current_info = info
                self._emit_thruster_particles(applied_action)
            self.last_requested_action = requested_action
            self.last_applied_action = applied_action
            self._update_particles(dt)

            if self.message_timer > 0.0:
                self.message_timer = max(0.0, self.message_timer - dt)

            self._draw()
            if record_payload is not None and self.recorder is not None:
                frame = self.screen if self.record_frames else None
                self.recorder.record_step(*record_payload, frame=frame)
            pygame.display.flip()
            if self.result.terminated or self.result.truncated:
                running = False

        pygame.quit()
        if self.recorder is not None and len(self.recorder.buffer) > 0:
            end_label = self.recorder.end_label()
            efficiency = None
            if end_label == "stable":
                efficiency = self._prompt_efficiency()
            else:
                print("종료 원인이 stable이 아니므로 효율성을 입력받지 않습니다. 분발하세요.")
            paths = self.recorder.save(efficiency=efficiency)
            print(f"recorded_experience: {paths['buffer']}")

    def _handle_keydown(self, event: pygame.event.Event) -> bool:
        """Handle one-shot key events such as reset, camera changes, and tuning."""

        if self._event_matches(event, pygame.K_ESCAPE):
            return False
        if self._event_matches(event, pygame.K_r):
            self._commit_panel_adjustments()
            self._reset_simulation("Simulation reset")
        elif self._event_matches(event, pygame.K_p):
            self.paused = not self.paused
            self._notify(f"Paused: {self.paused}")
        elif self.tuning_enabled and self._event_matches(event, pygame.K_t):
            self.show_panel = not self.show_panel
            self._notify(f"Tuning panel: {self.show_panel}")
        elif self.tuning_enabled and self._event_matches(event, pygame.K_F5):
            self._panel_dirty = False
            self._panel_dirty_label = ""
            self.scenario = load_scenario(self.config_path)
            self._apply_control_scheme_rotation_mode()
            self._rebuild_for_scenario("Reloaded scenario from disk")
        elif self.tuning_enabled and self._event_matches(event, pygame.K_F6):
            self._commit_panel_adjustments()
            save_path = self.scenario.source_path or self.config_path
            save_scenario(self.scenario, save_path)
            self._notify(f"Saved tuned scenario to {save_path.name}")
        elif self._event_matches(event, pygame.K_1):
            self.camera_mode = "system"
            self._notify("Camera: solar system")
        elif self._event_matches(event, pygame.K_2):
            self.camera_mode = "ship"
            self._notify("Camera: ship follow")
        elif self._event_matches(event, pygame.K_3):
            self.camera_mode = "target"
            self._notify("Camera: target planet")
        elif self._event_matches(event, pygame.K_z):
            self.zoom *= 1.12
        elif self._event_matches(event, pygame.K_x):
            self.zoom /= 1.12
        elif self.show_panel and self._event_matches(event, pygame.K_UP):
            self._move_selected_param(-1)
        elif self.show_panel and self._event_matches(event, pygame.K_DOWN):
            self._move_selected_param(+1)
        elif self.show_panel and self._event_matches(event, pygame.K_LEFT):
            self._adjust_selected_param(-1)
        elif self.show_panel and self._event_matches(event, pygame.K_RIGHT):
            self._adjust_selected_param(+1)
        return True

    def _handle_keyup(self, event: pygame.event.Event) -> None:
        """Commit or reset held-key UI interactions when keys are released."""
        if self._event_matches(event, pygame.K_LEFT) or self._event_matches(event, pygame.K_RIGHT):
            if self._horizontal_panel_direction() == 0:
                self._commit_panel_adjustments()
                self._reset_panel_adjust_repeat()
        elif self._event_matches(event, pygame.K_UP) or self._event_matches(event, pygame.K_DOWN):
            if self._vertical_panel_direction() == 0:
                self._reset_panel_select_repeat()

    def _current_action(self) -> np.ndarray:
        """Convert currently held keyboard state into the 4D control vector."""
        action = np.zeros(4, dtype=np.float64)
        action[0] = float(self._is_held(pygame.K_w)) - float(self._is_held(pygame.K_s))
        action[1] = float(self._is_held(pygame.K_d)) - float(self._is_held(pygame.K_a))
        if self.control_scheme == "jl":
            action[2] = float(self._is_held(pygame.K_l)) - float(self._is_held(pygame.K_j))
        else:
            action[3] = float(self._is_held(pygame.K_q)) - float(self._is_held(pygame.K_e))
        return action

    def _draw(self) -> None:
        """Render the current frame, HUD, and optional tuning panel."""
        self.screen.fill((7, 10, 18))
        world_width = self.width - (360 if self.show_panel else 0)
        world_rect = pygame.Rect(0, 0, world_width, self.height)
        panel_rect = pygame.Rect(world_width, 0, self.width - world_width, self.height)

        for star in self.star_field:
            if world_rect.collidepoint(star[0], star[1]):
                self.screen.fill(star[2], pygame.Rect(star[0], star[1], 2, 2))

        camera_center = self._camera_center()
        self._draw_orbits(world_rect, camera_center, self.zoom)
        self._draw_bodies(world_rect, camera_center, self.zoom)
        self._draw_particles(world_rect, camera_center, self.zoom)
        self._draw_prediction_guides(world_rect, camera_center, self.zoom)
        self._draw_ship(world_rect, camera_center, self.zoom, emphasize_marker=True)
        self._draw_ship_focus_inset(world_rect)
        self._draw_hud(world_rect)
        self._draw_debug_panel(world_rect)
        self._draw_mission_minimap(world_rect)

        if self.show_panel:
            self._draw_panel(panel_rect)

        if self.message_timer > 0.0:
            text = self.font.render(self.message, True, (240, 243, 247))
            self.screen.blit(text, (20, self.height - 34))

    def _camera_center(self) -> np.ndarray:
        """Return the world-space center point for the active camera mode."""
        if self.camera_mode == "ship":
            return self.result.ship.position
        if self.camera_mode == "target":
            return self.result.target_body.position
        return np.zeros(2, dtype=np.float64)

    def _draw_orbits(self, world_rect: pygame.Rect, camera_center: np.ndarray, zoom: float) -> None:
        """Render idealized orbit circles for the planets."""
        for body in self.scenario.planets:
            if body.orbit_radius <= 1e-6:
                continue
            orbit_center = self._world_to_screen(np.zeros(2, dtype=np.float64), camera_center, world_rect, zoom)
            orbit_radius = int(max(2.0, body.orbit_radius * zoom))
            pygame.draw.circle(self.screen, (32, 40, 64), orbit_center, orbit_radius, 1)

    def _draw_bodies(self, world_rect: pygame.Rect, camera_center: np.ndarray, zoom: float) -> None:
        """Render the sun and planets using their configured colors and sizes."""
        for body in self.result.bodies:
            position = self._world_to_screen(body.position, camera_center, world_rect, zoom)
            radius = max(3, int(body.config.radius * zoom))
            pygame.draw.circle(self.screen, body.config.color, position, radius)

    def _draw_ship(
        self,
        world_rect: pygame.Rect,
        camera_center: np.ndarray,
        zoom: float,
        emphasize_marker: bool = False,
    ) -> None:
        """Render the ship hull, landing legs, and active thrust plumes."""
        hull_points = self._ship_hull_points(camera_center, world_rect, zoom)
        pygame.draw.polygon(self.screen, self.scenario.ship.color, hull_points)
        pygame.draw.polygon(self.screen, (25, 28, 36), hull_points, 2)

        ship_center = self._world_to_screen(self.result.ship.position, camera_center, world_rect, zoom)
        if emphasize_marker and self.scenario.ship.radius * zoom < 4.5:
            marker_radius = max(8, int(12 * min(1.8, 0.35 / max(self.zoom, 0.001))))
            pygame.draw.circle(self.screen, (242, 246, 255), ship_center, marker_radius, 1)
            nose = (
                ship_center[0] + int(self._ship_up()[0] * marker_radius),
                ship_center[1] - int(self._ship_up()[1] * marker_radius),
            )
            pygame.draw.line(self.screen, (255, 188, 110), ship_center, nose, 2)

        for index, polygon in enumerate(self.simulation.leg_polygons()):
            color = (123, 245, 144) if self.result.ship.leg_contacts[index] else (200, 200, 215)
            polygon_points = [
                self._world_to_screen(point, camera_center, world_rect, zoom)
                for point in polygon
            ]
            pygame.draw.polygon(self.screen, color, polygon_points)
            pygame.draw.polygon(self.screen, (36, 42, 56), polygon_points, 1)

        action = self.last_applied_action
        if action[0] > 0.05:
            plume_center = self.result.ship.position - self._ship_up() * (self.scenario.ship.radius * 1.1)
            tail = plume_center - self._ship_up() * (self.scenario.ship.radius * (1.3 + action[0]))
            pygame.draw.line(
                self.screen,
                (255, 160, 96),
                self._world_to_screen(plume_center, camera_center, world_rect, zoom),
                self._world_to_screen(tail, camera_center, world_rect, zoom),
                3,
            )
        elif action[0] < -0.05:
            plume_center = self.result.ship.position + self._ship_up() * (self.scenario.ship.radius * 1.15)
            tail = plume_center + self._ship_up() * (self.scenario.ship.radius * (1.1 + abs(action[0])))
            pygame.draw.line(
                self.screen,
                (149, 218, 255),
                self._world_to_screen(plume_center, camera_center, world_rect, zoom),
                self._world_to_screen(tail, camera_center, world_rect, zoom),
                3,
            )

    def _draw_ship_focus_inset(self, world_rect: pygame.Rect) -> None:
        """Render a zoomed ship-follow inset so the spacecraft stays readable."""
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

        local_zoom = min(8.0, max(3.0, self.focus_zoom, self.zoom * 12.0))
        ship_center = self.result.ship.position
        previous_clip = self.screen.get_clip()
        self.screen.set_clip(inner_rect)
        self._draw_focus_grid(inner_rect)
        self._draw_bodies(inner_rect, ship_center, local_zoom)
        self._draw_particles(inner_rect, ship_center, local_zoom)
        self._draw_ship(inner_rect, ship_center, local_zoom, emphasize_marker=False)
        self._draw_force_vectors(inner_rect)
        self._draw_rotation_indicator(inner_rect)
        self.screen.set_clip(previous_clip)

        label = self.small_font.render("우주선 확대", True, (240, 243, 247))
        self.screen.blit(label, (inset_rect.right - label.get_width() - 14, inset_rect.top + 10))
        sublabel = self.small_font.render(f"x{local_zoom:.1f} 추적 뷰", True, (171, 182, 207))
        self.screen.blit(sublabel, (inset_rect.right - sublabel.get_width() - 14, inset_rect.top + 28))

    def _draw_hud(self, world_rect: pygame.Rect) -> None:
        """Render player-facing telemetry and control hints."""
        velocity = self.result.ship.velocity
        acceleration = self.result.ship.acceleration
        speed = float(np.linalg.norm(velocity))
        accel_mag = float(np.linalg.norm(acceleration))
        angular_velocity = float(self.result.ship.angular_velocity)
        angular_acceleration = float(self.result.ship.angular_acceleration)
        target_distance = self.simulation.surface_distance_to(self.result.target_body)
        lines = [
            f"시나리오: {self.scenario.name}",
            f"상태: {self.result.status}",
            f"임무: {self.scenario.mission.source_planet} -> {self.scenario.mission.target_planet}",
            f"입력 스킴: {'WASDQE' if self.control_scheme == 'qe' else 'WASDJL'}",
            f"시간: {self.result.elapsed_time:7.2f}s",
            f"속도 x/y: {velocity[0]:+7.2f}, {velocity[1]:+7.2f}",
            f"속도 크기: {speed:7.2f}",
            f"가속도 x/y: {acceleration[0]:+7.2f}, {acceleration[1]:+7.2f}",
            f"가속도 크기: {accel_mag:7.2f}",
            f"각속도: {angular_velocity:+7.3f} / 크기 {abs(angular_velocity):7.3f}",
            f"각가속도: {angular_acceleration:+7.3f} / 크기 {abs(angular_acceleration):7.3f}",
            f"연료: {self.result.ship.fuel:7.2f}",
            f"몸체 누적 충격: {self.result.ship.cumulative_hull_impact:7.2f}",
            f"다리 누적 충격: {self.result.ship.cumulative_leg_impacts[0]:6.2f}, {self.result.ship.cumulative_leg_impacts[1]:6.2f}",
            f"다리 각도: {self.result.ship.leg_angles[0]:5.2f}, {self.result.ship.leg_angles[1]:5.2f}",
            f"다리 각속도: {self.result.ship.leg_angular_velocities[0]:+5.2f}, {self.result.ship.leg_angular_velocities[1]:+5.2f}",
            f"회전 방향: {self.result.ship.rotation_direction:+.0f}",
            f"다리 접촉: {int(self.result.ship.leg_contacts[0])}, {int(self.result.ship.leg_contacts[1])}",
            f"목표 표면 거리: {target_distance:7.2f}",
            f"카메라: {self.camera_mode} / 메인 줌: {self.zoom:.2f}",
            f"확대 뷰 줌: {max(3.0, self.focus_zoom, self.zoom * 12.0):.2f}",
        ]
        if self.result.terminated or self.result.truncated:
            lines.append("에피소드 종료: R 키로 리셋")
        if self.result.reason:
            lines.append(f"사유: {self.result.reason}")

        y = 18
        for line in lines:
            text = self.font.render(line, True, (238, 240, 247))
            self.screen.blit(text, (18, y))
            y += 24

        control_text = [
            "조작",
            self._control_help_line(),
            "R 리셋, P 일시정지, 1/2/3 카메라, Z/X 줌",
        ]
        if self.tuning_enabled:
            control_text.extend(
                [
                    "T 패널, F5 다시 불러오기, F6 저장",
                    "좌/우는 숫자만 먼저 바뀌고, 떼는 순간 적용됩니다",
                ]
            )
        y = world_rect.height - 108
        for line in control_text:
            text = self.small_font.render(line, True, (197, 203, 220))
            self.screen.blit(text, (18, y))
            y += 18

    def _draw_debug_panel(self, world_rect: pygame.Rect) -> None:
        """Render runtime input and frame diagnostics for debugging control issues."""
        panel_rect = pygame.Rect(world_rect.right - 250, 18, 232, 156)
        if panel_rect.left < 16:
            return

        pygame.draw.rect(self.screen, (13, 19, 31), panel_rect, border_radius=12)
        pygame.draw.rect(self.screen, (66, 87, 126), panel_rect, 2, border_radius=12)

        fps_text = self.small_font.render(f"프레임레이트: {self.current_fps:5.1f}", True, (240, 243, 247))
        self.screen.blit(fps_text, (panel_rect.left + 12, panel_rect.top + 10))

        active_labels = self._active_key_labels()
        keys_text = self.small_font.render(
            f"입력 키: {' '.join(active_labels) if active_labels else '없음'}",
            True,
            (208, 216, 234),
        )
        self.screen.blit(keys_text, (panel_rect.left + 12, panel_rect.top + 30))

        requested_values = ", ".join(f"{value:+.1f}" for value in self.last_requested_action)
        requested_text = self.small_font.render(f"요청 액션: [{requested_values}]", True, (208, 216, 234))
        self.screen.blit(requested_text, (panel_rect.left + 12, panel_rect.top + 48))

        applied_values = ", ".join(f"{value:+.1f}" for value in self.last_applied_action)
        applied_text = self.small_font.render(f"적용 액션: [{applied_values}]", True, (208, 216, 234))
        self.screen.blit(applied_text, (panel_rect.left + 12, panel_rect.top + 66))

        state_text = self.small_font.render(self._control_status_text(), True, (208, 216, 234))
        self.screen.blit(state_text, (panel_rect.left + 12, panel_rect.top + 84))

        key_specs = self._control_key_specs()
        start_x = panel_rect.left + 12
        start_y = panel_rect.top + 108
        box_w = 24
        gap = 6
        for index, (label, key, scancode) in enumerate(key_specs):
            x = start_x + index * (box_w + gap)
            active = self._is_held(key, scancode)
            fill = (240, 179, 82) if active else (31, 41, 62)
            text_color = (28, 30, 36) if active else (226, 232, 244)
            key_rect = pygame.Rect(x, start_y, box_w, 24)
            pygame.draw.rect(self.screen, fill, key_rect, border_radius=6)
            pygame.draw.rect(self.screen, (96, 114, 154), key_rect, 1, border_radius=6)
            label_surface = self.small_font.render(label, True, text_color)
            self.screen.blit(label_surface, label_surface.get_rect(center=key_rect.center))

    def _draw_mission_minimap(self, world_rect: pygame.Rect) -> None:
        """Render a compact system view that always includes source and target orbits."""
        source_config = self._planet_config(self.scenario.mission.source_planet)
        target_config = self._planet_config(self.scenario.mission.target_planet)
        if source_config is None or target_config is None:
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

        required_radius = max(source_config.orbit_radius, target_config.orbit_radius, 1.0)
        sun_radius = self.scenario.sun.radius if self.scenario.sun is not None else 0.0
        required_radius += max(source_config.radius, target_config.radius, sun_radius)
        scale = min(inner_rect.width, inner_rect.height) * 0.48 / required_radius
        center = np.array(inner_rect.center, dtype=np.float64)

        previous_clip = self.screen.get_clip()
        self.screen.set_clip(inner_rect)
        pygame.draw.rect(self.screen, (7, 11, 20), inner_rect)

        source_name = self.scenario.mission.source_planet
        target_name = self.scenario.mission.target_planet
        orbit_center = tuple(center.astype(int))
        for planet in self.scenario.planets:
            if planet.name not in {source_name, target_name}:
                continue
            radius = max(2, int(planet.orbit_radius * scale))
            color = (92, 144, 219) if planet.name == source_name else (110, 211, 132)
            pygame.draw.circle(self.screen, color, orbit_center, radius, 1)

        if self.scenario.sun is not None:
            pygame.draw.circle(self.screen, self.scenario.sun.color, orbit_center, max(3, int(sun_radius * scale)))

        for body in self.result.bodies:
            if body.kind != "planet":
                continue
            position = self._minimap_point(body.position, center, scale)
            if not inner_rect.collidepoint(position):
                continue
            body_radius = max(3, int(body.config.radius * scale))
            pygame.draw.circle(self.screen, body.config.color, position, body_radius)
            if body.name == source_name:
                pygame.draw.circle(self.screen, (160, 206, 255), position, body_radius + 4, 1)
            elif body.name == target_name:
                pygame.draw.circle(self.screen, (178, 255, 174), position, body_radius + 4, 2)

        ship_position = self._minimap_point(self.result.ship.position, center, scale)
        if inner_rect.collidepoint(ship_position):
            curve_points = self._prediction_curve_points(
                ship_position,
                self.result.ship.velocity,
                self.result.ship.acceleration,
                scale,
                inner_rect,
                max_fraction=0.42,
            )
            guide_length = self._guide_endpoint_length(ship_position, curve_points)
            self._draw_velocity_guide(inner_rect, ship_position, self.result.ship.velocity, guide_length, (96, 178, 255))
            if len(curve_points) >= 2:
                pygame.draw.lines(self.screen, (255, 184, 96), False, curve_points, 2)
            pygame.draw.circle(self.screen, (242, 246, 255), ship_position, 4)
            pygame.draw.circle(self.screen, (255, 188, 110), ship_position, 7, 1)

        self.screen.set_clip(previous_clip)

        label = self.small_font.render("MINIMAP", True, (236, 240, 248))
        self.screen.blit(label, (map_rect.left + 12, map_rect.top + 8))
        route = self.small_font.render(f"{source_name} -> {target_name}", True, (181, 191, 213))
        self.screen.blit(route, (map_rect.left + 12, map_rect.top + 26))

    def _draw_prediction_guides(self, world_rect: pygame.Rect, camera_center: np.ndarray, zoom: float) -> None:
        """Draw velocity and acceleration-influenced prediction guides in the main view."""
        origin = self._world_to_screen(self.result.ship.position, camera_center, world_rect, zoom)
        if not world_rect.collidepoint(origin):
            return

        curve_points = self._prediction_curve_points(
            origin,
            self.result.ship.velocity,
            self.result.ship.acceleration,
            zoom,
            world_rect,
            max_fraction=0.38,
        )
        guide_length = self._guide_endpoint_length(origin, curve_points)

        previous_clip = self.screen.get_clip()
        self.screen.set_clip(world_rect)
        self._draw_velocity_guide(world_rect, origin, self.result.ship.velocity, guide_length, (96, 178, 255))
        if len(curve_points) >= 2:
            pygame.draw.lines(self.screen, (255, 184, 96), False, curve_points, 2)
        self.screen.set_clip(previous_clip)

    def _prediction_curve_points(
        self,
        origin: tuple[int, int],
        velocity: np.ndarray,
        acceleration: np.ndarray,
        scale: float,
        clip_rect: pygame.Rect,
        max_fraction: float,
    ) -> list[tuple[int, int]]:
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

    def _guide_endpoint_length(self, origin: tuple[int, int], points: list[tuple[int, int]]) -> float:
        if len(points) < 2:
            return 0.0
        offset = np.array(points[-1], dtype=np.float64) - np.array(origin, dtype=np.float64)
        return float(np.linalg.norm(offset))

    def _draw_velocity_guide(
        self,
        clip_rect: pygame.Rect,
        origin: tuple[int, int],
        velocity: np.ndarray,
        length: float,
        color: tuple[int, int, int],
    ) -> None:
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

    def _clip_line_endpoint(
        self,
        origin: tuple[int, int],
        end: tuple[int, int],
        clip_rect: pygame.Rect,
    ) -> tuple[int, int]:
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

    def _minimap_point(self, world_position: np.ndarray, center: np.ndarray, scale: float) -> tuple[int, int]:
        return (
            int(center[0] + world_position[0] * scale),
            int(center[1] - world_position[1] * scale),
        )

    def _planet_config(self, name: str):
        for planet in self.scenario.planets:
            if planet.name == name:
                return planet
        return None

    def _draw_panel(self, rect: pygame.Rect) -> None:
        """Render the live parameter tuning panel."""
        pygame.draw.rect(self.screen, (18, 23, 33), rect)
        pygame.draw.line(self.screen, (48, 60, 86), (rect.left, 0), (rect.left, rect.bottom), 2)

        current_index = self.selected_param + 1 if self.tunable_params else 0
        total_count = len(self.tunable_params)
        header = self.font.render("튜닝", True, (245, 247, 251))
        self.screen.blit(header, (rect.left + 16, 16))
        summary = self.small_font.render(f"현재 변수: {current_index} / {total_count}", True, (204, 210, 225))
        self.screen.blit(summary, (rect.left + 16, 38))
        helper_lines = [
            "위/아래: 변수 선택",
            "좌/우: 값 조정",
            "좌/우를 떼는 순간 환경에 적용",
            "Shift: 더 빠르고 크게 조정",
        ]
        y = 62
        for line in helper_lines:
            text = self.small_font.render(line, True, (190, 196, 212))
            self.screen.blit(text, (rect.left + 16, y))
            y += 18
        if self._panel_dirty:
            pending = self.small_font.render("적용 대기 중", True, (255, 214, 117))
            self.screen.blit(pending, (rect.right - pending.get_width() - 16, 38))

        list_top = 136
        list_bottom = rect.bottom - 24
        row_height = 22
        indicator_margin = 18
        content_top = list_top + indicator_margin
        content_bottom = list_bottom - indicator_margin
        visible_count = max(1, (content_bottom - content_top) // row_height)
        max_start = max(0, total_count - visible_count)
        start = min(max(0, self.selected_param - visible_count // 2), max_start)
        end = min(total_count, start + visible_count)
        y = content_top
        for index in range(start, end):
            param = self.tunable_params[index]
            active = index == self.selected_param
            color = (255, 244, 156) if active else (225, 228, 236)
            label = f"{param.display_label}: {param.display_value()}"
            text = self.small_font.render(label, True, color)
            if active:
                pygame.draw.rect(
                    self.screen,
                    (40, 52, 78),
                    pygame.Rect(rect.left + 10, y - 2, rect.width - 20, 18),
                    border_radius=6,
                )
            self.screen.blit(text, (rect.left + 18, y))
            y += 22

        if total_count > 0:
            track_rect = pygame.Rect(rect.right - 18, content_top, 4, max(24, content_bottom - content_top))
            pygame.draw.rect(self.screen, (45, 57, 82), track_rect, border_radius=4)
            thumb_height = max(18, int(track_rect.height * min(1.0, visible_count / total_count)))
            max_scroll = max(1, total_count - visible_count)
            progress = min(1.0, max(0.0, start / max_scroll))
            thumb_y = track_rect.top + int((track_rect.height - thumb_height) * progress)
            thumb_rect = pygame.Rect(track_rect.left - 2, thumb_y, 8, thumb_height)
            pygame.draw.rect(self.screen, (225, 181, 96), thumb_rect, border_radius=6)

            if start > 0:
                up_center_x = rect.right - 28
                up_center_y = list_top + 7
                pygame.draw.polygon(
                    self.screen,
                    (225, 181, 96),
                    [
                        (up_center_x, up_center_y - 7),
                        (up_center_x - 7, up_center_y + 5),
                        (up_center_x + 7, up_center_y + 5),
                    ],
                )
                more_up = self.small_font.render(f"위 {start}개", True, (214, 220, 234))
                self.screen.blit(more_up, (rect.left + 18, list_top + 1))

            if end < total_count:
                down_center_x = rect.right - 28
                down_center_y = list_bottom - 7
                pygame.draw.polygon(
                    self.screen,
                    (225, 181, 96),
                    [
                        (down_center_x, down_center_y + 7),
                        (down_center_x - 7, down_center_y - 5),
                        (down_center_x + 7, down_center_y - 5),
                    ],
                )
                more_down = self.small_font.render(f"아래 {total_count - end}개", True, (214, 220, 234))
                self.screen.blit(more_down, (rect.left + 18, list_bottom - 14))

    def _world_to_screen(
        self,
        world_position: np.ndarray,
        camera_center: np.ndarray,
        world_rect: pygame.Rect,
        zoom: float | None = None,
    ) -> tuple[int, int]:
        """Map a world-space point into screen-space under the current camera."""
        active_zoom = self.zoom if zoom is None else zoom
        screen_x = world_rect.centerx + int((world_position[0] - camera_center[0]) * active_zoom)
        screen_y = world_rect.centery - int((world_position[1] - camera_center[1]) * active_zoom)
        return screen_x, screen_y

    def _reset_simulation(self, message: str) -> None:
        """Rebuild the simulation using the current in-memory scenario values."""
        self._rebuild_env()
        if self.recorder is not None:
            self.recorder.reset(self.current_observation, self.current_info)
        self.last_requested_action = np.zeros(4, dtype=np.float64)
        self.last_applied_action = np.zeros(4, dtype=np.float64)
        self._notify(message)

    def _rebuild_for_scenario(self, message: str) -> None:
        """Refresh editable bindings and restart after a parameter change."""
        self._apply_control_scheme_rotation_mode()
        self._reset_simulation(message)
        self.tunable_params = self._build_tunable_params()

    def _rebuild_env(self) -> None:
        self.env = AdvancedLunarLanderEnv(scenario=self.scenario)
        self.scenario = self.env.scenario
        self.current_observation, self.current_info = self.env.reset()
        self._sync_from_env()

    def _sync_from_env(self) -> None:
        self.simulation = self.env.simulation
        self.result = self.env.result

    def _apply_control_scheme_rotation_mode(self) -> None:
        """Keep the ship rotation mode aligned with the selected keyboard scheme."""
        if self.control_scheme == "qe":
            self.scenario.ship.rotation_control_mode = "constant"
        else:
            self.scenario.ship.rotation_control_mode = "jl_constant"

    def _notify(self, message: str) -> None:
        """Show a short transient message in the HUD."""
        self.message = message
        self.message_timer = 3.0

    def _ship_up(self) -> np.ndarray:
        """Return the ship's local up vector in world coordinates."""
        angle = self.result.ship.angle
        return np.array([-sin(angle), cos(angle)], dtype=np.float64)

    def _draw_rotation_indicator(self, rect: pygame.Rect) -> None:
        """Draw a curved arrow for pure angular control inside the ship inset."""
        turn = float(self.last_applied_action[3])
        if abs(turn) <= 0.05:
            return

        center = np.array(rect.center, dtype=np.float64)
        radius = min(rect.width, rect.height) * 0.22
        color = (255, 184, 96)
        if turn > 0.0:
            path = self._screen_arc_points(center, radius, np.deg2rad(-30.0), np.deg2rad(210.0), 36)
            direction_text = "반시계 회전"
        else:
            path = self._screen_arc_points(center, radius, np.deg2rad(210.0), np.deg2rad(-30.0), 36)
            direction_text = "시계 회전"

        pygame.draw.lines(self.screen, color, False, [tuple(point.astype(int)) for point in path], 3)
        head = path[-1]
        previous = path[-2]
        tangent = head - previous
        tangent = tangent / max(np.linalg.norm(tangent), 1e-6)
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        base = head - tangent * 12.0
        left = base + normal * 5.0
        right = base - normal * 5.0
        pygame.draw.polygon(
            self.screen,
            color,
            [
                tuple(head.astype(int)),
                tuple(left.astype(int)),
                tuple(right.astype(int)),
            ],
        )
        label = self.small_font.render(direction_text, True, (246, 225, 177))
        self.screen.blit(label, (rect.left + 12, rect.bottom - 26))

    def _draw_force_vectors(self, rect: pygame.Rect) -> None:
        """Draw external force, thrust force, and total force vectors in the inset."""
        external_force, thrust_force, total_force = self._force_vectors()
        entries = [
            ("외력", external_force, (116, 190, 255), np.array([-26.0, 24.0], dtype=np.float64)),
            ("추력", thrust_force, (255, 118, 118), np.array([26.0, 24.0], dtype=np.float64)),
            ("합력", total_force, (206, 128, 255), np.array([0.0, -28.0], dtype=np.float64)),
        ]
        max_arrow_length = min(rect.width, rect.height) * 0.26
        force_scale = max_arrow_length / 160.0
        ship_center = np.array(rect.center, dtype=np.float64)

        for label, vector, color, origin_offset in entries:
            origin = ship_center + origin_offset
            magnitude = float(np.linalg.norm(vector))
            if magnitude > 1e-6:
                direction = vector / magnitude
                arrow_length = min(max_arrow_length, max(6.0, magnitude * force_scale))
                screen_delta = np.array([direction[0], -direction[1]], dtype=np.float64) * arrow_length
                tip = origin + screen_delta
            else:
                tip = origin
            self._draw_arrow(origin, tip, color, width=3)
            pygame.draw.circle(self.screen, color, origin.astype(int), 3)

        legend_entries = [
            ("외력", external_force, (116, 190, 255)),
            ("추력", thrust_force, (255, 118, 118)),
            ("합력", total_force, (206, 128, 255)),
        ]
        legend_y = rect.top + 10
        for label, vector, color in legend_entries:
            text = self.small_font.render(f"{label} |F| {np.linalg.norm(vector):6.2f}", True, color)
            self.screen.blit(text, (rect.left + 12, legend_y))
            legend_y += 18

    def _ship_basis(self) -> tuple[np.ndarray, np.ndarray]:
        """Return local right/up basis vectors for VFX and UI helpers."""
        angle = self.result.ship.angle
        right = np.array([cos(angle), sin(angle)], dtype=np.float64)
        up = np.array([-sin(angle), cos(angle)], dtype=np.float64)
        return right, up

    def _draw_focus_grid(self, rect: pygame.Rect) -> None:
        """Draw lightweight frame guides inside the zoomed ship inset."""
        center = rect.center
        pygame.draw.line(self.screen, (28, 40, 68), (rect.left, center[1]), (rect.right, center[1]), 1)
        pygame.draw.line(self.screen, (28, 40, 68), (center[0], rect.top), (center[0], rect.bottom), 1)
        pygame.draw.circle(self.screen, (34, 48, 78), center, min(rect.width, rect.height) // 4, 1)

    def _ship_hull_points(
        self,
        camera_center: np.ndarray,
        world_rect: pygame.Rect,
        zoom: float,
    ) -> list[tuple[int, int]]:
        """Return the shared AND-gate hull outline in screen coordinates."""
        local_points = ship_hull_local_points(self.scenario.ship.radius)
        return [self._ship_local_to_screen(point, camera_center, world_rect, zoom) for point in local_points]

    def _ship_local_to_world(self, local_point: np.ndarray) -> np.ndarray:
        """Transform a ship-local point into world coordinates."""
        right, up = self._ship_basis()
        return self.result.ship.position + right * local_point[0] + up * local_point[1]

    def _ship_local_to_screen(
        self,
        local_point: np.ndarray,
        camera_center: np.ndarray,
        world_rect: pygame.Rect,
        zoom: float,
    ) -> tuple[int, int]:
        """Transform a ship-local point directly into screen coordinates."""
        return self._world_to_screen(self._ship_local_to_world(local_point), camera_center, world_rect, zoom)

    def _screen_arc_points(
        self,
        center: np.ndarray,
        radius: float,
        start_angle: float,
        end_angle: float,
        steps: int,
    ) -> list[np.ndarray]:
        """Sample an arc using screen-space coordinates while preserving visual direction."""
        angles = np.linspace(start_angle, end_angle, steps)
        return [
            np.array(
                [
                    center[0] + radius * cos(angle),
                    center[1] - radius * sin(angle),
                ],
                dtype=np.float64,
            )
            for angle in angles
        ]

    def _draw_arrow(
        self,
        origin: np.ndarray,
        tip: np.ndarray,
        color: tuple[int, int, int],
        width: int = 2,
    ) -> None:
        """Draw a simple arrow in screen coordinates."""
        start = tuple(origin.astype(int))
        end = tuple(tip.astype(int))
        pygame.draw.line(self.screen, color, start, end, width)

        delta = tip - origin
        length = float(np.linalg.norm(delta))
        if length <= 1.0:
            return

        direction = delta / length
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        head_size = min(10.0, max(6.0, length * 0.18))
        base = tip - direction * head_size
        left = base + normal * (head_size * 0.45)
        right = base - normal * (head_size * 0.45)
        pygame.draw.polygon(
            self.screen,
            color,
            [
                tuple(tip.astype(int)),
                tuple(left.astype(int)),
                tuple(right.astype(int)),
            ],
        )

    def _thrust_force_vector(self) -> np.ndarray:
        """Return the linear thrust force generated by the applied action."""
        action = self.last_applied_action
        right, up = self._ship_basis()
        ship = self.scenario.ship
        return (
            up * action[0] * ship.main_thruster_force
            + right * action[1] * ship.lateral_thruster_force
            - right * action[2] * ship.offset_thruster_force
        )

    def _force_vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return external force, thrust force, and total force for the current frame."""
        total_force = self.result.ship.acceleration * self.result.ship.current_mass
        thrust_force = self._thrust_force_vector()
        external_force = total_force - thrust_force
        return external_force, thrust_force, total_force

    def _emit_thruster_particles(self, action: np.ndarray) -> None:
        """Spawn short-lived flame particles from active thrusters."""
        right, up = self._ship_basis()
        radius = self.scenario.ship.radius
        ship_position = self.result.ship.position

        if action[0] > 0.05:
            origin = ship_position - up * (radius * 1.1)
            self._spawn_particle_burst(origin, -up, right, action[0], radius_scale=0.42)
        elif action[0] < -0.05:
            origin = ship_position + up * (radius * 1.05)
            self._spawn_particle_burst(origin, up, right, abs(action[0]), radius_scale=0.30)

        if abs(action[1]) > 0.05:
            direction = -right * np.sign(action[1])
            origin = ship_position + direction * (radius * 0.95)
            self._spawn_particle_burst(origin, direction, up, abs(action[1]), radius_scale=0.26)

        if abs(action[2]) > 0.05:
            direction = right * np.sign(action[2])
            origin = ship_position + up * (radius * 0.4) + direction * (radius * 0.9)
            self._spawn_particle_burst(origin, direction, up, abs(action[2]), radius_scale=0.24)

        if len(self.engine_particles) > 700:
            self.engine_particles = self.engine_particles[-700:]

    def _spawn_particle_burst(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        spread_axis: np.ndarray,
        intensity: float,
        radius_scale: float,
    ) -> None:
        """Create a small burst of engine particles with warm flame colors."""
        intensity = float(max(0.0, min(1.0, intensity)))
        count = 2 + int(7 * intensity)
        flame_colors = [
            (255, 244, 214),
            (255, 215, 120),
            (255, 159, 76),
            (237, 88, 58),
        ]
        for _ in range(count):
            ttl = float(self.rng.uniform(0.16, 0.34))
            position = origin + spread_axis * self.rng.uniform(-self.scenario.ship.radius * radius_scale, self.scenario.ship.radius * radius_scale)
            velocity = (
                direction * self.rng.uniform(14.0, 28.0)
                + spread_axis * self.rng.uniform(-5.5, 5.5)
                + self.result.ship.velocity * 0.08
            )
            size = float(self.rng.uniform(1.4, 3.6))
            color = flame_colors[int(self.rng.integers(0, len(flame_colors)))]
            self.engine_particles.append(
                EngineParticle(
                    position=position.astype(np.float64),
                    velocity=velocity.astype(np.float64),
                    ttl=ttl,
                    max_ttl=ttl,
                    size=size,
                    color=color,
                )
            )

    def _update_particles(self, dt: float) -> None:
        """Advance and cull engine particles."""
        updated_particles: list[EngineParticle] = []
        for particle in self.engine_particles:
            particle.position = particle.position + particle.velocity * dt
            particle.velocity = particle.velocity * (1.0 - min(0.85, 1.8 * dt))
            particle.ttl -= dt
            if particle.ttl > 0.0:
                updated_particles.append(particle)
        self.engine_particles = updated_particles

    def _draw_particles(self, world_rect: pygame.Rect, camera_center: np.ndarray, zoom: float) -> None:
        """Render all active engine particles in the requested camera view."""
        for particle in self.engine_particles:
            fraction = max(0.0, min(1.0, particle.ttl / max(particle.max_ttl, 1e-6)))
            position = self._world_to_screen(particle.position, camera_center, world_rect, zoom)
            if not world_rect.collidepoint(position):
                continue
            color = tuple(int(channel * (0.35 + 0.65 * fraction)) for channel in particle.color)
            radius = max(1, int(particle.size * max(0.75, zoom * 0.8)))
            pygame.draw.circle(self.screen, color, position, radius)

    def _is_held(self, key: int, scancode: int | None = None) -> bool:
        """Return whether the given pygame key code is currently pressed."""
        lookup_scancode = KEY_SCANCODES.get(key) if scancode is None else scancode
        return key in self.held_keys or (lookup_scancode is not None and lookup_scancode in self.held_scancodes)

    def _event_matches(self, event: pygame.event.Event, key: int) -> bool:
        """Match a key event by either logical key code or physical scancode."""
        return event.key == key or getattr(event, "scancode", None) == KEY_SCANCODES.get(key)

    def _is_shift_held(self) -> bool:
        """Return whether either shift key is currently pressed."""
        return self._is_held(pygame.K_LSHIFT) or self._is_held(pygame.K_RSHIFT)

    @staticmethod
    def _prompt_efficiency() -> str:
        valid_values = {"1", "0", "-1"}
        while True:
            value = input("이번 에피소드의 효율성은? : ").strip()
            if value in valid_values:
                return value
            print("1, 0, -1 중 하나를 입력해주세요.")

    def _adjust_selected_param(self, direction: int, repeat_mode: bool = False) -> None:
        """Apply one parameter nudge and delay the simulation rebuild until key release."""
        if not self.show_panel or not self.tunable_params:
            return
        param = self.tunable_params[self.selected_param]
        magnitude = 5.0 if self._is_shift_held() else 1.0
        param.apply_delta(direction * param.nudge_step() * magnitude)
        self._panel_dirty = True
        self._panel_dirty_label = param.label
        if not repeat_mode:
            self._panel_adjust_direction = direction
            self._panel_adjust_hold_time = 0.0
            self._panel_adjust_accumulator = 0.0

    def _update_panel_adjustment(self, dt: float) -> None:
        """Repeat left/right parameter nudges while the key is held, with acceleration."""
        if not self.show_panel or not self.tunable_params:
            self._reset_panel_adjust_repeat()
            return
        direction = self._horizontal_panel_direction()
        if direction == 0:
            return
        if direction != self._panel_adjust_direction:
            self._panel_adjust_direction = direction
            self._panel_adjust_hold_time = 0.0
            self._panel_adjust_accumulator = 0.0
            return

        self._panel_adjust_hold_time += dt
        initial_delay = 0.35 if not self._is_shift_held() else 0.18
        if self._panel_adjust_hold_time < initial_delay:
            return

        elapsed_repeat = self._panel_adjust_hold_time - initial_delay
        repeat_rate = 4.0 + min(18.0, elapsed_repeat * 12.0)
        if self._is_shift_held():
            repeat_rate *= 1.6
        self._panel_adjust_accumulator += repeat_rate * dt
        while self._panel_adjust_accumulator >= 1.0:
            self._panel_adjust_accumulator -= 1.0
            self._adjust_selected_param(direction, repeat_mode=True)

    def _reset_panel_adjust_repeat(self) -> None:
        """Clear the held-key repeat state used by the tuning panel."""
        self._panel_adjust_direction = 0
        self._panel_adjust_hold_time = 0.0
        self._panel_adjust_accumulator = 0.0

    def _commit_panel_adjustments(self) -> None:
        """Apply any pending parameter edits by rebuilding the simulation once."""
        if not self._panel_dirty:
            return
        label = self._panel_dirty_label or self.tunable_params[self.selected_param].label
        self._panel_dirty = False
        self._panel_dirty_label = ""
        self._rebuild_for_scenario(f"Applied {label}")

    def _move_selected_param(self, direction: int, repeat_mode: bool = False) -> None:
        """Move the selected tuning row, with optional held-key repeat state."""
        if not self.show_panel or not self.tunable_params:
            return
        self.selected_param = (self.selected_param + direction) % len(self.tunable_params)
        if not repeat_mode:
            self._panel_select_direction = direction
            self._panel_select_hold_time = 0.0
            self._panel_select_accumulator = 0.0

    def _update_panel_selection(self, dt: float) -> None:
        """Repeat up/down parameter selection while the key is held, with light acceleration."""
        if not self.show_panel or not self.tunable_params:
            self._reset_panel_select_repeat()
            return
        direction = self._vertical_panel_direction()
        if direction == 0:
            return
        if direction != self._panel_select_direction:
            self._panel_select_direction = direction
            self._panel_select_hold_time = 0.0
            self._panel_select_accumulator = 0.0
            return

        self._panel_select_hold_time += dt
        initial_delay = 0.32 if not self._is_shift_held() else 0.18
        if self._panel_select_hold_time < initial_delay:
            return

        elapsed_repeat = self._panel_select_hold_time - initial_delay
        repeat_rate = 5.0 + min(7.0, elapsed_repeat * 5.0)
        if self._is_shift_held():
            repeat_rate *= 1.3
        self._panel_select_accumulator += repeat_rate * dt
        while self._panel_select_accumulator >= 1.0:
            self._panel_select_accumulator -= 1.0
            self._move_selected_param(direction, repeat_mode=True)

    def _reset_panel_select_repeat(self) -> None:
        """Clear the held-key repeat state used by parameter navigation."""
        self._panel_select_direction = 0
        self._panel_select_hold_time = 0.0
        self._panel_select_accumulator = 0.0

    def _horizontal_panel_direction(self) -> int:
        """Return the currently held left/right adjustment direction."""
        return int(self._is_held(pygame.K_RIGHT)) - int(self._is_held(pygame.K_LEFT))

    def _vertical_panel_direction(self) -> int:
        """Return the currently held down/up navigation direction."""
        return int(self._is_held(pygame.K_DOWN)) - int(self._is_held(pygame.K_UP))

    def _active_key_labels(self) -> list[str]:
        """Return currently held action keys as short display labels."""
        return [label for label, key, scancode in self._control_key_specs() if self._is_held(key, scancode)]

    def _control_status_text(self) -> str:
        """Summarize why input may not be affecting the current frame."""
        if self.paused:
            return "입력 상태: 일시정지 중"
        if self.result.terminated or self.result.truncated:
            return "입력 상태: 에피소드 종료로 정지"
        if self.result.ship.fuel <= 1e-6 and np.any(np.abs(self.last_requested_action) > 0.0):
            return "입력 상태: 연료 부족으로 0 처리"
        return "입력 상태: 정상 적용 중"

    @staticmethod
    def _load_font(size: int) -> pygame.font.Font:
        """Load a font that can display both Latin text and Korean labels."""
        candidates = [
            "Apple SD Gothic Neo",
            "Noto Sans CJK KR",
            "NanumGothic",
            "Malgun Gothic",
            "Arial Unicode MS",
            "Arial",
        ]
        for name in candidates:
            font_path = pygame.font.match_font(name)
            if font_path:
                return pygame.font.Font(font_path, size)
        return pygame.font.SysFont(None, size)

    def _build_star_field(self, count: int) -> list[tuple[int, int, tuple[int, int, int]]]:
        """Generate a deterministic decorative star field for the background."""
        rng = np.random.default_rng(42)
        stars: list[tuple[int, int, tuple[int, int, int]]] = []
        for _ in range(count):
            x = int(rng.integers(0, self.width))
            y = int(rng.integers(0, self.height))
            shade = int(rng.integers(120, 220))
            stars.append((x, y, (shade, shade, min(255, shade + 20))))
        return stars

    def _control_key_specs(self) -> list[tuple[str, int, int]]:
        """Return only the keys that are active in the current control scheme."""
        specs = [
            ("W", pygame.K_w, pygame.KSCAN_W),
            ("A", pygame.K_a, pygame.KSCAN_A),
            ("S", pygame.K_s, pygame.KSCAN_S),
            ("D", pygame.K_d, pygame.KSCAN_D),
        ]
        if self.control_scheme == "jl":
            specs.extend([("J", pygame.K_j, pygame.KSCAN_J), ("L", pygame.K_l, pygame.KSCAN_L)])
        else:
            specs.extend([("Q", pygame.K_q, pygame.KSCAN_Q), ("E", pygame.K_e, pygame.KSCAN_E)])
        return specs

    def _control_message(self) -> str:
        """Return the startup hint text for the active control scheme."""
        if self.control_scheme == "jl":
            base = "W/S, A/D, J/L로 조작."
        else:
            base = "W/S, A/D, Q/E로 조작."
        if self.tuning_enabled:
            return f"{base} 방향키로 파라미터를 조정하세요."
        return base

    def _control_help_line(self) -> str:
        """Return the short help text shown in the HUD for the control scheme."""
        if self.control_scheme == "jl":
            return "W/S 메인, A/D 측면, J/L 이동+회전, 무입력 공중 자동 감속"
        return "W/S 메인, A/D 측면, Q/E 회전"

    def _build_tunable_params(self) -> list[TunableParameter]:
        """Expose the most important scenario knobs to the in-game tuning UI."""
        rules = self.scenario.rules
        toggle_formatter = lambda value: "켜짐" if value >= 0.5 else "꺼짐"
        params: list[TunableParameter] = [
            TunableParameter(
                "rules.randomize_planet_phases",
                "행성 위치 랜덤 시작",
                getter=lambda: 1.0 if rules.randomize_planet_phases_on_reset else 0.0,
                setter=lambda value: setattr(rules, "randomize_planet_phases_on_reset", value >= 0.5),
                step=1.0,
                minimum=0.0,
                maximum=1.0,
                formatter=toggle_formatter,
            ),
            TunableParameter(
                "rules.terminate_on_success",
                "성공 시 종료",
                getter=lambda: 1.0 if rules.terminate_on_success else 0.0,
                setter=lambda value: setattr(rules, "terminate_on_success", value >= 0.5),
                step=1.0,
                minimum=0.0,
                maximum=1.0,
                formatter=toggle_formatter,
            ),
            TunableParameter(
                "rules.terminate_on_wrong_body_landing",
                "오착륙 시 종료",
                getter=lambda: 1.0 if rules.terminate_on_wrong_body_landing else 0.0,
                setter=lambda value: setattr(rules, "terminate_on_wrong_body_landing", value >= 0.5),
                step=1.0,
                minimum=0.0,
                maximum=1.0,
                formatter=toggle_formatter,
            ),
            TunableParameter(
                "rules.terminate_on_escape",
                "경계 이탈 시 종료",
                getter=lambda: 1.0 if rules.terminate_on_escape else 0.0,
                setter=lambda value: setattr(rules, "terminate_on_escape", value >= 0.5),
                step=1.0,
                minimum=0.0,
                maximum=1.0,
                formatter=toggle_formatter,
            ),
            TunableParameter(
                "rules.terminate_on_timeout",
                "시간 초과 시 종료",
                getter=lambda: 1.0 if rules.terminate_on_timeout else 0.0,
                setter=lambda value: setattr(rules, "terminate_on_timeout", value >= 0.5),
                step=1.0,
                minimum=0.0,
                maximum=1.0,
                formatter=toggle_formatter,
            ),
            TunableParameter(
                "rules.landing_hold_time",
                "착륙 안정 시간",
                getter=lambda: rules.landing_hold_time,
                setter=lambda value: setattr(rules, "landing_hold_time", value),
                step=0.05,
                minimum=0.0,
            ),
            TunableParameter(
                "global.time_step",
                "시간 간격",
                getter=lambda: self.scenario.time_step,
                setter=lambda value: setattr(self.scenario, "time_step", value),
                step=0.002,
                minimum=0.005,
            ),
            TunableParameter(
                "global.boundary",
                "월드 경계",
                getter=lambda: self.scenario.world_boundary,
                setter=lambda value: setattr(self.scenario, "world_boundary", value),
                step=50.0,
                minimum=500.0,
            ),
        ]
        if self.scenario.sun is not None:
            params.extend(
                [
                    TunableParameter(
                        "sun.radius",
                        "태양 반지름",
                        getter=lambda: self.scenario.sun.radius,
                        setter=lambda value: setattr(self.scenario.sun, "radius", value),
                        step=4.0,
                        minimum=20.0,
                    ),
                    TunableParameter(
                        "sun.gravity_parameter",
                        "태양 중력 파라미터",
                        getter=lambda: self.scenario.sun.gravity_parameter,
                        setter=lambda value: setattr(self.scenario.sun, "gravity_parameter", value),
                        step=500.0,
                        minimum=1.0,
                    ),
                    TunableParameter(
                        "sun.surface_friction",
                        "태양 표면 마찰",
                        getter=lambda: self.scenario.sun.surface_friction,
                        setter=lambda value: setattr(self.scenario.sun, "surface_friction", value),
                        step=0.05,
                        minimum=0.0,
                        maximum=5.0,
                    ),
                ]
            )
        planet_params: list[TunableParameter] = []

        for planet in self.scenario.planets:
            prefix = planet.name.lower()
            planet_params.extend(
                [
                    TunableParameter(
                        f"{prefix}.radius",
                        f"{planet.name} 반지름",
                        getter=lambda planet=planet: planet.radius,
                        setter=lambda value, planet=planet: setattr(planet, "radius", value),
                        step=2.0,
                        minimum=8.0,
                    ),
                    TunableParameter(
                        f"{prefix}.gravity_parameter",
                        f"{planet.name} 중력 파라미터",
                        getter=lambda planet=planet: planet.gravity_parameter,
                        setter=lambda value, planet=planet: setattr(planet, "gravity_parameter", value),
                        step=25.0,
                        minimum=1.0,
                    ),
                    TunableParameter(
                        f"{prefix}.surface_friction",
                        f"{planet.name} 표면 마찰",
                        getter=lambda planet=planet: planet.surface_friction,
                        setter=lambda value, planet=planet: setattr(planet, "surface_friction", value),
                        step=0.05,
                        minimum=0.0,
                        maximum=5.0,
                    ),
                    TunableParameter(
                        f"{prefix}.orbit_radius",
                        f"{planet.name} 공전 반지름",
                        getter=lambda planet=planet: planet.orbit_radius,
                        setter=lambda value, planet=planet: setattr(planet, "orbit_radius", value),
                        step=20.0,
                        minimum=50.0,
                    ),
                    TunableParameter(
                        f"{prefix}.orbit_period",
                        f"{planet.name} 공전 주기",
                        getter=lambda planet=planet: planet.orbit_period,
                        setter=lambda value, planet=planet: setattr(planet, "orbit_period", value),
                        step=10.0,
                        minimum=20.0,
                    ),
                    TunableParameter(
                        f"{prefix}.phase",
                        f"{planet.name} 초기 위상",
                        getter=lambda planet=planet: planet.phase if planet.phase is not None else 0.0,
                        setter=lambda value, planet=planet: setattr(planet, "phase", value),
                        step=0.05,
                        formatter=lambda value, planet=planet: "랜덤" if planet.phase is None else f"{value:.3f}",
                    ),
                    TunableParameter(
                        f"{prefix}.safe_speed",
                        f"{planet.name} 안전 착륙 속도",
                        getter=lambda planet=planet: planet.safe_landing_speed,
                        setter=lambda value, planet=planet: setattr(planet, "safe_landing_speed", value),
                        step=0.5,
                        minimum=1.0,
                    ),
                ]
            )

        ship = self.scenario.ship
        params.extend(
            [
                TunableParameter(
                    "ship.dry_mass",
                    "우주선 건조 질량",
                    getter=lambda: ship.dry_mass,
                    setter=lambda value: setattr(ship, "dry_mass", value),
                    step=1.0,
                    minimum=1.0,
                ),
                TunableParameter(
                    "ship.leg_joint_lower_angle",
                    "다리 최소 각도",
                    getter=lambda: ship.leg_joint_lower_angle,
                    setter=lambda value: setattr(ship, "leg_joint_lower_angle", value),
                    step=0.02,
                    minimum=0.05,
                    maximum=max(ship.leg_joint_upper_angle - 0.02, 0.07),
                ),
                TunableParameter(
                    "ship.leg_joint_upper_angle",
                    "다리 최대 각도",
                    getter=lambda: ship.leg_joint_upper_angle,
                    setter=lambda value: setattr(ship, "leg_joint_upper_angle", value),
                    step=0.02,
                    minimum=max(ship.leg_joint_lower_angle + 0.02, 0.07),
                    maximum=1.4,
                ),
                TunableParameter(
                    "ship.leg_joint_motor_speed",
                    "다리 복원 속도",
                    getter=lambda: ship.leg_joint_motor_speed,
                    setter=lambda value: setattr(ship, "leg_joint_motor_speed", value),
                    step=0.05,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.leg_joint_max_torque",
                    "다리 최대 토크",
                    getter=lambda: ship.leg_joint_max_torque,
                    setter=lambda value: setattr(ship, "leg_joint_max_torque", value),
                    step=0.5,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.leg_joint_damping",
                    "다리 감쇠",
                    getter=lambda: ship.leg_joint_damping,
                    setter=lambda value: setattr(ship, "leg_joint_damping", value),
                    step=0.1,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.leg_friction",
                    "다리 마찰",
                    getter=lambda: ship.leg_friction,
                    setter=lambda value: setattr(ship, "leg_friction", value),
                    step=0.05,
                    minimum=0.0,
                    maximum=5.0,
                ),
                TunableParameter(
                    "ship.fuel_capacity",
                    "연료 용량",
                    getter=lambda: ship.fuel_capacity,
                    setter=lambda value: setattr(ship, "fuel_capacity", value),
                    step=1.0,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.fuel_burn_rate",
                    "연료 소모율",
                    getter=lambda: ship.fuel_burn_rate,
                    setter=lambda value: setattr(ship, "fuel_burn_rate", value),
                    step=0.1,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.main_thruster",
                    "메인 엔진 힘",
                    getter=lambda: ship.main_thruster_force,
                    setter=lambda value: setattr(ship, "main_thruster_force", value),
                    step=2.0,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.lateral_thruster",
                    "사이드 엔진 힘",
                    getter=lambda: ship.lateral_thruster_force,
                    setter=lambda value: setattr(ship, "lateral_thruster_force", value),
                    step=1.0,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.offset_force",
                    "오프셋 엔진 힘",
                    getter=lambda: ship.offset_thruster_force,
                    setter=lambda value: setattr(ship, "offset_thruster_force", value),
                    step=1.0,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.offset_torque",
                    "오프셋 토크",
                    getter=lambda: ship.offset_thruster_torque,
                    setter=lambda value: setattr(ship, "offset_thruster_torque", value),
                    step=0.5,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.angular_torque",
                    "회전 가감속 세기",
                    getter=lambda: ship.angular_thruster_torque,
                    setter=lambda value: setattr(ship, "angular_thruster_torque", value),
                    step=0.5,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.idle_angular_brake_acceleration",
                    "JL 자동 감속 각가속도",
                    getter=lambda: ship.idle_angular_brake_acceleration,
                    setter=lambda value: setattr(ship, "idle_angular_brake_acceleration", value),
                    step=0.1,
                    minimum=0.0,
                ),
                TunableParameter(
                    "ship.initial_altitude",
                    "초기 고도",
                    getter=lambda: ship.initial_altitude,
                    setter=lambda value: setattr(ship, "initial_altitude", value),
                    step=1.0,
                    minimum=0.0,
                ),
            ]
        )
        if self.control_scheme == "qe":
            params.extend(
                [
                TunableParameter(
                    "ship.constant_rotation_speed",
                    "QE 목표 각속도",
                    getter=lambda: ship.constant_rotation_speed,
                    setter=lambda value: setattr(ship, "constant_rotation_speed", value),
                    step=0.05,
                    minimum=0.0,
                ),
                ]
            )
        params.extend(planet_params)
        return params


def run_game(
    config_path: Path,
    width: int = 1440,
    height: int = 900,
    control_scheme: str = "qe",
    tuning_enabled: bool = False,
    record_path: Path | None = None,
    record_buffer_size: int = 100000,
    record_info: bool = True,
    record_frames: bool = False,
    record_frame_stride: int = 1,
) -> None:
    """Convenience function used by the CLI to launch the pygame sandbox."""
    SandboxGame(
        config_path=config_path,
        width=width,
        height=height,
        control_scheme=control_scheme,
        tuning_enabled=tuning_enabled,
        record_path=record_path,
        record_buffer_size=record_buffer_size,
        record_info=record_info,
        record_frames=record_frames,
        record_frame_stride=record_frame_stride,
    ).run()
